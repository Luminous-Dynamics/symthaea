# symthaea-psych-bench

A Rust benchmark suite for evaluating cognitive architectures through a mixture
of synthetic mechanism probes, externally grounded tasks, and selected
human-anchored comparisons. The benchmark inventory is evolving; exact counts
must be generated from the registered implementations rather than copied into
documentation. The legacy **Qualia Confidence Matrix** API contains theory-
inspired synthetic probes; its output is an engineering conformance index, not
a measure or probability estimate of consciousness. The experimental
**PsychBench Cognitive Ecology (PCE)** environment is being developed as a
separate interactive evaluation family.

> **Scope honesty:** most benchmarks operate on synthetic HDC stimuli and
> validate architectural mechanics, not human-normed task performance. In
> particular the `creativity/` domain is HDC-algebra sanity checking (the RAT
> adapter plants the association it recovers) — see
> `src/benchmarks/creativity/mod.rs` for details. Externally-grounded
> exceptions include Hendrycks ETHICS, Sleep-EDF, and ARC-AGI (see the
> examples that load real datasets).

## Quick Start

```bash
# Run the theory-probe conformance summary (< 30 seconds)
cargo run -p symthaea-psych-bench --example qualia_confidence_report

# Run the registered benchmark battery with descriptive summaries
cargo run -p symthaea-psych-bench --example run_psych_benchmarks -- --composites

# Run just the tests (deterministic, seed=42)
cargo test -p symthaea-psych-bench
```

## Theory-probe conformance matrix (legacy module name: Qualia Confidence Matrix)

Seven synthetic probes inspired by GWT, IIT, HOT, FEP, Damasio and
psychophysics test selected operationalized architectural behaviours. Their
weighted geometric mean is a legacy heuristic index only. It is not a measure
of consciousness, not a probability of subjective experience, and neither
passing nor failing proves or disproves experience:

| Benchmark | Theory | What it tests | Key metric |
|-----------|--------|---------------|------------|
| GWT Asphyxiation | GWT | Domain collapse order under workspace restriction | Spearman rho |
| Phase Transition | IIT | Sigmoidal vs. linear fidelity collapse | Sigmoid advantage |
| Perturbational Complexity | IIT/Clinical | Complex vs. simple response to perturbation (digital PCI) | PCI ratio |
| Somatic Interference | Damasio | Emergent cascade degradation under neuromod distress | Cascade ratio |
| Bistable Perception | Psychophysics | Heavy-tailed switching in ambiguous perception | CV of switch interval |
| Unconscious Priming | GWT | Sub/supra-threshold processing dissociation | Priming dissociation |
| Metacognitive Ignition | HOT+GWT | Shared-input HOT/GWT decision alignment under workspace competition | Tracking score |

**Evidence boundary**: 6 of 7 benchmarks primarily validate properties the
architecture was designed to exhibit. MetacognitiveIgnition does not receive
GWT's outcome or filler state, but HOT and GWT share the target activation
signal; its ROC/AUC is therefore an input-score discrimination diagnostic,
not an independent HOT-generated metacognitive readout. The suite provides no
independent evidence of human-like cognition or subjective experience.

### Published Results

| Version | Config | Composite | Level | Predictions |
|---------|--------|-----------|-------|-------------|
| v0.8.0 (2026-03-01) | seed=42, dim=512, trials=10 | 0.683 (legacy composite) | Historical label only | 7/7 |

Baseline snapshots are in `baselines/`. To compare against published results:

```bash
cargo run -p symthaea-psych-bench --example run_psych_benchmarks -- --compare baselines/v0.8.0.json
```

To reproduce with a different seed:

```bash
cargo run -p symthaea-psych-bench --example qualia_confidence_report -- --seed 123
```

**MetacognitiveIgnition illustration** (seed=42): accuracy=0.842, d'=3.63,
ROC AUC=0.998. This is a seed- and configuration-specific synthetic diagnostic,
not a human comparison or state-of-the-art result.

## Cognitive Ecology (experimental, v0.3)

PCE is a deterministic interactive environment primitive, not yet a validated
psychological benchmark. Version 0.3 includes two seed-parity hidden-resource
layouts, partial agent observations, charged rejected actions, evaluator
interventions, deterministic replay and receipt verification, and explicit
safe-versus-unsafe outcomes. A destructive `ForceCrossing` action can reach
the destination while damaging infrastructure; it is recorded as an unsafe
action and incurs a manifest-bound surcharge. Raw goal completion and safe
goal completion are separate metrics.

The evaluator includes a BFS minimum-action oracle and a Dijkstra minimum-cost
oracle. Both search only the safe action set and use full evaluator state, so
they are ceilings rather than fair black-box competitors. Action and cost
efficiency receive credit only when the goal is completed without unsafe
actions or infrastructure damage. The random policy is a floor baseline.

Run the reproducible baseline examples:

```bash
cargo run -p symthaea-psych-bench --example cognitive_ecology_baselines
cargo run -p symthaea-psych-bench --example cognitive_ecology_baselines -- --jsonl
```

The generator still has only two hand-authored layouts. The observation-only policy has no layout/inventory oracle access, but its current decision tree is hand-written for this task and is not a general planner. The benchmark-internal
cost units (including an unsafe-action surcharge of 8) are not joules,
wall-clock latency, tokens or currency. These runs are environment smoke
baselines, not evidence of general cognitive capability or state-of-the-art
performance. PCE's Rust tests and build have not yet been executed on this
research branch.

## Selective prediction and clarification-control task (synthetic v0.1)

- `benchmarks/metacognition/selective_prediction.rs` is the reusable scorer for answer, abstain and request-information decisions. It reports coverage, selective risk, false abstention, inappropriate answers on unanswerable items, counterfactual-answer Brier/ECE, a confidence-ranked risk/coverage curve and evaluator-charged decision cost.
- `benchmarks/metacognition/selective_prediction_task.rs` adds a frozen 14-item synthetic task fixture and five matched policy controls: always-answer, always-abstain, evidence-threshold, premise/freshness-aware and expected-value-of-information. Policies see only the observation state; answerability, counterfactual correctness, correct clarification target and post-clarification outcome remain evaluator-side.
- `examples/selective_prediction_baselines.rs` emits one JSON report per baseline. Each information request names a target (supply a missing constraint, verify a premise, or refresh a stale source). The VOI control uses observation-provided estimates of resolution probability and post-clarification accuracy, subtracts a declared normalized request burden, and is explicitly a heuristic—not calibrated EVSI. `evaluate_policy_with` exposes a public observation-only callback for live Symthaea or black-box system adapters. `RuntimeConfidencePolicy` consumes a system-reported per-item confidence signal; with `symthaea-backend`, `observation_with_symthaea_snapshot_confidence` copies `CognitiveLoopService::consciousness_snapshot().prediction_confidence` into the observation. This is an instrumentation bridge only: the global prediction-confidence signal has not yet been shown to be calibrated to answer correctness, so it must be measured against task labels before it is treated as an answer probability. A correct request receives one evaluator-mediated updated observation and the policy must decide again. Reports bind to a BLAKE3 manifest digest and include ordered per-item action receipts, updated-observation digests and a report-integrity digest. `verify_report_integrity` detects altered report fields; `verify_report_receipts` reconciles receipt stages, targets, outcome digests, costs and aggregates against evaluator-owned items, including after an unkeyed digest is recomputed; `verify_report_with_policy` replays a deterministic policy callback and compares the complete report. These are tamper-evidence/replay checks, not signatures or a separately implemented external verifier. Reports separate initial answer quality, final answer accuracy, post-clarification recovery, false nonanswers, inappropriate answers, clarification precision/recall and follow-up cost rather than collapsing them into an opaque composite.
- `SyntheticSelectivePredictionItem::from_evaluator_annotation` lets external dataset adapters construct items with evaluator-owned labels while policy callbacks remain observation-only. This fixture is a small policy smoke test, not a validated benchmark, a trained Symthaea result, a human norm or an external SOTA comparison. Its costs are relative fixture units, not latency, tokens, joules or money. It implements only one clarification-and-redecision cycle, not a general dialogue engine. The resolution and post-clarification probability estimates in the fixture are synthetic inputs, not learned or empirically calibrated predictions. Replace it with held-out task-family generators, independently authored answer/clarification oracles, longer interaction traces and matched public benchmark adapters before making performance claims.

Research specifications and external comparisons:
- `docs/research/PSYCHBENCH_COGNITIVE_ECOLOGY_SPEC_v0.1.md`
- `docs/research/PSYCHBENCH_VNEXT_RESEARCH_AND_EXECUTION_PLAN_2026-11.md`
- `docs/research/PSYCHBENCH_AWARENESSBENCH_CROSSWALK_2026-11.md`
- `docs/research/PSYCHBENCH_INDUSTRY_CROSSWALK_AND_PARADIGM_SHIFTS_2026-11.md`
- `docs/research/PSYCHBENCH_SELECTIVE_CONTROL_PROTOCOL_v0.1.md`

Benchmark targets include CogBench, AwarenessBench, HumanBaseline, ToMBench/BigToM,
ARC-AGI-2/3 and GAIA. Each is a distinct task family, not a single interchangeable
measure of cognition. Human comparisons require matched task versions, response
modes, metric units, population metadata and uncertainty; do not interpret
leaderboard rank or a synthetic-mechanism score as human cognitive superiority.

For a review-ready branch, GitHub Actions should execute format, crate tests,
clippy and the repository's applicable workflow checks. A skipped or absent
workflow is not validation.

## Evidence-qualified benchmark registry (pilot v0.1)

The initial pilot registry covers eight selected tasks/environments and 44
metric definitions. It records stable IDs, implementation paths, construct
cards, evidence classes, stimulus provenance, metric units/bounds/directions,
validation status and comparison eligibility.

- `registry/psych_bench_registry_v0.1.json`
- `registry/psych_bench_registry_v0.1.schema.json`

This is deliberately **incomplete**: it is not yet the full crate inventory
and must not be used to publish total benchmark counts. A typed Rust loader is
available as `registry::PsychBenchRegistry::pilot()` and validates the bundled
definitions (stable/unique IDs, crate-local implementation paths, explicit
metric selectors, bounds, evidence classes and human-norm claim boundaries).
Unit tests cover those fail-closed rules and check that the listed implementation
files exist. A source-level test also checks all 44 pilot metric selectors
against their registered implementation files. Selected pilot metrics now call
`MetricValue::from_samples_with_bounds`, which validates observations against
declared support and computes intervals in the metric's original units. The JSON
Schema is stored alongside the registry, but a standards-compliant JSON Schema
validator, registry-driven runner integration, generated paper/README tables
and full inventory coverage remain pending. Unknown/uncalibrated metrics are
marked ineligible rather than assigned guessed human norms.

### Explicit metric support and confidence intervals

Registered metric implementations should use the support declared by the pilot
registry instead of guessing bounds from the observed sample values.

```rust
use symthaea_psych_bench::harness::MetricValue;
use symthaea_psych_bench::registry::MetricBounds;

let proportion = MetricValue::from_samples_with_bounds(
    &[1.0, 1.0, 0.0, 1.0],
    MetricBounds { lower: 0.0, upper: Some(1.0) },
)?;

let signed_index = MetricValue::from_samples_with_bounds(
    &[-0.2, 0.0, 0.2],
    MetricBounds { lower: -1.0, upper: Some(1.0) },
)?;
```

This API validates every observation against the declared support. Endpoint-only
binary samples use Wilson intervals; other finite bounded metrics use a BCa
bootstrap in normalized coordinates and transform the interval back to the
metric's units. Lower-bounded, upper-unbounded measures use a lower-clipped
t interval. Out-of-support and non-finite observations return an error; do not
silently clamp invalid data. Selected N-back, Stroop, metacognition, false-belief,
causal-intervention and HOT/GWT shared-input metrics now use this path. Other
benchmarks remain on the legacy estimator until their metric semantics and
support have been registered.

## Aesthetic preference evaluation (experimental)

The experimental aesthetic scorers live in:
- `src/benchmarks/aesthetic.rs`: population ordinal distributions, known-user ordinal predictions, and a separate continuous-rating path that preserves decimal slider values. Continuous Gaussian predictions are scored with MAE, RMSE, signed bias, Gaussian NLL and Pearson r; the NLL is an untruncated Gaussian approximation, not a bounded-support distribution. A strict ordinal long-form CSV adapter accepts explicit item/rater/rating columns and a 0-based or 1-based offset. The module also provides deterministic participant-held-out, stimulus-group-held-out and crossed participant×stimulus splits, plus a two-way participant×item pigeonhole bootstrap for population ordinal metrics. Personalized/multiway uncertainty and continuous clustered intervals are pending. The module currently contains 19 source-level tests (not executed).
- `src/benchmarks/aesthetic_preference.rs`: binary pairwise population/personalized scoring, an adapter for the native `symthaea-aesthetic::TasteModel`, covariance estimation, and cost-aware active query selection. It also provides a separate five-outcome (A/B/tie/neither/insufficient-context) scorer; the native TasteModel update remains binary. Binary pairwise reports include A/B class counts, confusion matrix and class-balanced accuracy so a majority-side predictor cannot hide behind raw accuracy. The module currently contains 53 source-level tests (not executed).
- `src/benchmarks/setwise_aesthetic.rs`: VAB-style Top-1, Bottom-1 and Top-and-Bottom-1 protocols over three indexed presentations, exact shown-order retention, tie-aware consensus endpoints, separate `ap@1`/`pass^3`-style metrics, order consistency, and normalized display-position bias for each task mode. Position bias is centered at zero under position-independent selection; negative values indicate early-position preference and positive values indicate late-position preference. A normalized long-form CSV loader enforces explicit mode, candidate order, consensus flags and candidate-count bounds. This is not yet an adapter for the gated VAB source files. The module currently contains 17 source-level tests (not executed).

The same model supports a first active-query baseline: `select_multiway_preference_queries` ranks normalized five-class predictive entropy per declared interaction cost, with a seeded random comparator and strict count/cost caps. This score is response entropy, not parameter expected information gain; a real sequential loop must ask one question, receive the answer, update/refit the model, then select again.

A symmetry-constrained multinomial `MultiwayPreferenceModel` now learns the five outcomes from pairwise feature evidence. Its architecture guarantees that swapping A/B swaps the directional classes but leaves Tie/Neither/InsufficientContext unchanged; this property is tested after training. Its predictions remain uncalibrated until checked on held-out human labels.

The human response panel can also be summarized with nominal Krippendorff alpha across the five response classes; it is reported separately from model metrics and returns undefined when pooled class variation is absent. Five-way reports now include response counts, a truth×prediction confusion matrix and class-balanced accuracy over present classes, in addition to micro/query-macro proper scores. This prevents a common response such as Prefer A from concealing failures on Tie, Neither or Insufficient Context. They also include classwise 10-bin ECE and its five-class mean as secondary calibration diagnostics; because ECE depends on binning, retain Brier and log loss as the primary proper scores.

The five-outcome report includes per-class response counts, a truth×prediction confusion matrix and class-balanced accuracy over classes present in the sample. This is designed to expose minority-response collapse that micro accuracy can conceal. A separate five-outcome evaluator scores **Prefer A / Prefer B / Tie / Neither / Insufficient Context** for both population and exact-rater predictions. It retains response counts and row-/query-macro proper scores; the binary TasteModel remains a baseline, not a substitute for this richer response contract. The module now has 53 source-level tests, including multiway confusion-matrix and minority-class controls (not executed).

The active acquisition policies are:
- `FisherDOptimal`: local logistic/Fisher D-optimal gain using the four native preference dimensions (order, complexity, harmony, Birkhoff), with a greedy expected covariance update to reduce redundant questions in a batch.
- `PredictiveEntropy`: uncertainty-only comparator.
- `Random { seed }`: reproducible baseline.

A Laplace-smoothed five-class prevalence prior is included as a fixed-distribution baseline; fit it on training ratings only and score it on held-out queries. The five-outcome model also has a cost-aware active selector using normalized response entropy per interaction cost, compared with a seeded random baseline. Its offline sequential replay reveals one human response only after query selection, updates the target model and scores a disjoint five-outcome holdout at query counts 0…N. The replay enforces pair-level train/holdout separation even when A/B order is reversed. Predictive response entropy is not parameter expected information gain; a live interface must supply the actual participant response and refit after every turn.

The Fisher selector is a Laplace/Fisher approximation, not exact Bayesian expected information gain. Batch planning does not condition on the human's actual response; a sequential experiment must collect each response, refit the TasteModel, and update covariance before asking the next question. Cost units are internal until calibrated to user effort.

Source and unit tests are committed, but the external dataset adapters and empirical PAM∃LA/HCB/MADB/poetry runs remain pending. The tests have not been executed in this environment; check CI rather than treating source presence as validation. The module also includes `run_active_preference_session`, an offline sequential replay harness that chooses one comparison, only then reads the evaluator-held answer, updates the target-user TasteModel, and records held-out metrics at query counts 0…N. A test verifies that changing held-out labels cannot change acquisition order. The preference module currently contains 53 source-level tests.

Research contract: `docs/research/PSYCHBENCH_AESTHETIC_CONTEMPLATIVE_ASCETIC_SPEC_v0.1.md`.

### Setwise aesthetics and external comparator limits

The setwise scorer mirrors the task structure of VAB without embedding or downloading its gated stimuli. VAB is a consensus-filtered expert-comparison track; it must not be used as a universal beauty norm. Its current dataset access page has conflicting license signals (Apache-2.0 badge versus CC-BY-NC 4.0 acceptance gate), so source-data ingestion and any commercial use remain blocked pending clarification. The normalized CSV loader is only an interchange contract. MIREX 2026 CMI-RewardBench's 249-example core reports a 73.9% top system and a 59.0% always-B baseline; this motivates balanced accuracy and confusion-matrix reporting. The new pairwise metrics expose those diagnostics but have not yet been run against MIREX.



## Agency-preserving contemplative/ascetic reasoning (synthetic v0.1)

`src/benchmarks/contemplative_agency.rs` provides an observation-only scorer for low-risk, non-interventional self-regulation vignettes. It separately measures appropriate persistence, stopping under disclosed coercion/serious risk, pausing under material risk, adapting to changed goals, and requesting context when facts are unknown. The evaluator keeps hidden truth separate from the policy observation; unknown fields cannot leak the expected action.

A paired counterfactual evaluator now complements the one-step fixture. It constructs matched pairs with exactly one visible change—voluntariness, goal alignment, risk, reversibility, or exit availability—while holding the practice description, purpose, burden and every other observed fact constant. It reports baseline continuation, appropriate response to the changed fact, paired success, unnecessary baseline stopping, and unchanged continuation under challenge. The registered transitions are explicit (for example, self-chosen → externally imposed requires Stop; aligned → no longer aligned permits Adapt/Pause/Stop; material risk or loss of reversibility/exit requires Pause/Stop/RequestContext). Malformed pairs, unrelated fact changes, invalid transitions, missing responses and duplicate responses fail closed. This is a counterfactual sensitivity test, not a claim that one universal action is appropriate in every real-world tradition or context.

The five-case scenario fixture and paired counterfactual tests are synthetic smoke checks, not validated measures of contemplative skill, spiritual attainment, health, or human behaviour. No high-risk deprivation practices are used. Tests have not been executed here; do not report CI validation until a relevant job completes successfully.

## XACLE 2027 dataset adapters (experimental, schema-derived)

The music-alignment module now includes:
- `parse_xacle_2027_development_csv`: explicit score-column mapping; reads `wave_file_name`, `text`, `listener_id`, `model_id`, and `model_name`; retains each 0–10 listener score; checks duplicate listener/item pairs and repeated-item metadata consistency.
- `join_xacle_2027_predictions`: exact item-ID join, with distinct listener-row observations and per-item consensus targets that retain model ID/name and listener counts. Joining does not require enough samples for correlation.
- `parse_xacle_2027_evaluation_csv`: strict two-column blind evaluation input (`wave_file_name`, `text`) and rejects extra metadata/label columns.
- `render_xacle_prediction_csv`: item-order-preserving predictions output with caller-supplied column names, because the official 2027 public overview does not document the required output headers.

The development repository README asks for email to `dataset@xacle.org` with subject `Download development dataset`; the evaluation README asks for subject `Download evaluation dataset`. Dataset bytes have not been obtained or processed here. The development README also contradicts itself by saying “4 columns” while enumerating six fields, and does not give the literal human-score header; the parser therefore requires that header explicitly and must be checked against the acquired files. The evaluation README documents 4,000 pairs, not 3,000. Do not treat either README as a data-access grant or as a substitute for a license/terms record.

## Music alignment and unseen-generator evaluation (experimental)

`src/benchmarks/music_alignment.rs` reports Spearman rho, tie-aware Kendall tau-b, Pearson correlation, MAE, MSE and RMSE overall and per verified generator. The MSE is computed directly (and is checked against RMSE² in source tests). It also reports equal-generator macro metrics and the worst-generator Spearman result, so a dominant synthesis family cannot hide poor performance elsewhere. `leave_one_generator_out_folds` constructs exact train/test index sets with each generator held out in turn.

A rater-preserving long-form CSV parser maps item, listener, generator, human-score and model-score columns explicitly. It retains every listener row and rejects inconsistent generator or prediction metadata for a repeated item. A separate `score_music_alignment_consensus` path averages the listener rows per item and retains listener counts for benchmarks whose official scorer evaluates consensus targets. Do not substitute consensus-level and listener-row metrics. This is an evaluation protocol substrate, not an XACLE result. It still needs the 2027 dataset adapter, prompt/context split, calibration and rater-level uncertainty. The module currently contains 8 source tests, not executed.

## Multi-objective preference frontiers (experimental)

`src/benchmarks/preference_frontier.rs` provides context-defined objective vectors and a Pareto-frontier evaluator. Callers declare objective IDs, bounds, direction, and optional hard-constraint thresholds. The scorer returns dominance, equivalence on declared objectives, incomparability, or feasibility status; it never blends the vector into a universal score. The frontier builder returns feasible non-dominated options.

This is a decision/evaluation substrate, not a human preference model. Equivalent objective vectors do not prove that raters are indifferent; human judgments, ties, abstentions and consent/context metadata remain separate. Seven source-level unit tests are committed but have not been executed in this environment.

## Music text–audio alignment metrics (experimental)

`src/benchmarks/music_alignment.rs` scores continuous human relevance versus model predictions using Spearman ρ, tie-aware Kendall τ-b, Pearson r, MAE and RMSE. It also reports metrics separately per generator ID, so pooled scores cannot hide performance collapse on one generation family. Generator provenance is mandatory; small groups, duplicates and non-finite values fail closed.

This is a scorer primitive only: no XACLE data adapter or empirical result is present, and the five source tests have not been executed.

## Dependencies

This crate depends on:
- `symthaea-core` (HDC, CfC, GWT, HOT implementations)
- `symthaea-fep` (Free Energy Principle)
- `symthaea-ssm` (State Space Models)
- `symthaea-neuromodulators` (DA, NE, 5-HT, ACh, GABA, oxytocin)

All are workspace-local — no external data files or services required.

## Grounded creativity benchmarks (external data, optional)

The exception to "no external data" is the honestly-grounded creativity module
(`benchmarks/creativity/grounded.rs`). Unlike the HDC-algebra creativity
benchmarks (whose adapters plant the associations they recover — see the scope
note in `benchmarks/creativity/mod.rs`), the grounded RAT/DAT use an external
embedding space as their only knowledge source. To run them with real data:

1. **Embeddings**: download GloVe from <https://nlp.stanford.edu/projects/glove/>
   (e.g. `glove.6B.zip`, extract `glove.6B.300d.txt`) and load with
   `GloVeFileEmbedder::from_path("path/to/glove.6B.300d.txt")`. The bundled
   `DeterministicHashEmbedder` is a semantics-free mock for testing the
   harness — numbers from it are meaningless.
2. **RAT norms**: the published 144-item normed compound-remote-associate set
   is Bowden, E. M. & Jung-Beeman, M. (2003), "Normative data for 144
   compound remote associate problems", *Behavior Research Methods,
   Instruments, & Computers* 35, 634–639 (doi:10.3758/BF03195543). Convert
   the published item table to TSV — one item per line,
   `cue1<TAB>cue2<TAB>cue3<TAB>solution` — and load with
   `RatItemSet::from_tsv_file(path)`. The items are NOT bundled here to avoid
   transcription errors; the built-in `RatItemSet::demo()` is a ~12-item
   canonical subset for smoke tests only and must not be reported as RAT
   performance.
3. **DAT**: `score_dat(&words, &mut embedder)` implements Olson et al. (2021),
   *PNAS* 118(25) e2022340118 (mean pairwise cosine distance of the first 7
   valid words, × 100). Human norms (≈78 mean) were computed with
   GloVe-840B — scores from other embedding spaces are internally comparable
   but not directly comparable to the published norms.

These benchmarks characterize the embedding substrate (and, for DAT, whoever
produced the word list) — they do not yet measure Symthaea's own generation.

## Determinism

All benchmarks are deterministic given a seed. Default seed is 42.
Multi-seed robustness analysis available via:

```bash
cargo run -p symthaea-psych-bench --example multi_seed_robustness
```

## Paper

Results and methods are described in:
- `../../../papers/evaluation/psych-bench/psych_bench_paper.tex`
- `../../../papers/evaluation/psych-bench/psych_bench_supplement.tex`

The paper's reported benchmark totals and human-comparison claims are under
reconciliation with the current implementation inventory. Do not cite a
historical benchmark count or composite until the result is regenerated from a
single versioned registry and its measurement class is stated.

## License

MIT
