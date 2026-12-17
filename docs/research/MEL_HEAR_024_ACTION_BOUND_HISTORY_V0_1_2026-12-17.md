# MEL-HEAR-024 — action-bound conditional evidence replay v0.1

**Status:** research implementation authored on a branch stacked on the exact PR #14514 head; Rust formatting, compilation, tests, and hosted exact-head checks remain pending.  
**Date:** 17 December 2026  
**Parent:** [#14426 — dependence-aware sequential listening](https://github.com/Luminous-Dynamics/symthaea/issues/14426)  
**Generic inference dependency:** [#14514 — exact history-conditional evidence updates](https://github.com/Luminous-Dynamics/symthaea/pull/14514)

## 1. Why this layer exists

A history-conditional likelihood is necessary but not sufficient for a trustworthy measurement replay.

A channel label does not identify the measurement that actually ran. Two analyses can use the same audio under different windows, transforms, feature extractors, checkpoints, calibration epochs, or thresholds. Conversely, two differently named channels can be copies or descendants of the same source bytes.

The evaluator therefore needs to bind every observed result to the exact action definition and execution, including:

- action ID and implementation digest;
- canonical configuration digest;
- source artifact, exact input artifact, and support/window digest;
- result schema and measurement-model digest;
- calibration scope and calibration receipt digest;
- evidence-lineage receipt digest;
- action-execution, observation, and authority-verification receipt digests;
- the exact conditional-likelihood model digest and ordered observation history.

This tranche deliberately composes the generic posterior implementation in #14514. It does not add a second likelihood engine, scheduler, authority system, separator, or audio classifier.

## 2. Posterior semantics

For hidden musical state \(h\), exact prior observation history \(\mathcal H_t\), and selected measurement action \(a_t\), the update is:

\[
P(h\mid \mathcal H_t,y_t,a_t)
\propto P(y_t\mid h,a_t,\mathcal H_t)P(h\mid\mathcal H_t).
\]

The likelihood law is indexed by the action ID. The history prefix is ordered and uses action IDs plus outcome IDs. The action catalog freezes each action ID to its implementation, configuration, input artifact/support, result schema, measurement model, calibration scope/receipt, and evidence-lineage reference.

Replay first validates every actual observation against its catalogued action, then maps the validated ordered history into the existing generic history evaluator. Missing conditional history still fails closed in that evaluator. No marginal-independence fallback is added.

## 3. Authority and proof boundaries

This adapter checks that digest references are well-formed and mutually consistent. It does **not** prove that a digest points to authentic bytes, that a calibration was valid, that a permission was granted, or that a source-lineage graph is statistically independent.

Before constructing a request, the caller must resolve and independently verify:
1. source and derived artifact bytes;
2. action implementation/configuration and result-schema artifacts;
3. the actual execution and observation receipts;
4. the calibration receipt and its measurement-time scope;
5. the Mycelix authority/lineage verification receipt;
6. the exact conditional-likelihood model artifact.

A SHA-256 digest is an integrity reference, not a signer identity or trust anchor. Mycelix remains authoritative for identity, rights, source lineage, and revocation. This module must not self-authorize an action or promote an unverified receipt.

The current v0.1 contract allows one use of each action ID per replay. A materially different support window/configuration is a distinct action ID. Repeated acquisitions must be modelled as distinct action definitions with their own exact support and receipts; they are not silently treated as independent repetitions.

## 4. Implemented surface

New module: research/decision-predictability-benchmark/src/action_bound_history.rs.

It adds:
- bounded action catalog (64 actions), replay (64 observations), conditional table (4,096 rows), and exact-history depth (64);
- typed measurement-action and observation records;
- strict lowercase SHA-256 string and identifier validation;
- exact source, input, support, implementation, configuration, schema, measurement-model, calibration, lineage, and conditional-model identity checks;
- unique action and receipt enforcement;
- conditional-history references checked against registered actions and prior modeled outcomes;
- typed failure on missing history via the existing evaluator;
- action/receipt trace returned alongside the generic posterior;
- 14 authored Rust tests, including configuration/calibration/lineage/source substitution, duplicate receipt/action, unregistered action, unmodeled history, strict digest format, and a shared-history positive replay.

src/lib.rs exports this module. No existing evaluator API is changed.

## 5. Benchmark programme: MEL-HEAR-024-CB

The action-bound evaluator should be compared on a frozen synthetic-known-answer corpus first, then on rights-cleared real-audio material.

### Required causal/dependence strata

- exact duplicate report and deterministic copied feature;
- same waveform, different transform/window;
- two feature names sharing the same encoder/checkpoint;
- separator output and its source mixture;
- two stems from one separator invocation;
- overlapping source windows;
- shared room/reverb, renderer, calibration, or gain-control nuisance;
- truly independent complementary measurement;
- stale or revoked calibration;
- changed action/configuration with stable human-readable channel label;
- changed source, support, model, lineage, authority, or receipt digest;
- unmodeled history, impossible observation, and outcome-order swap.

### Matched baselines

1. No new probe / best single probe.
2. Naive marginal multiplication under conditional independence.
3. The exact-prefix conditional evaluator from #14514.
4. The exact joint-likelihood oracle on synthetic cases.
5. A robust/bounded dependence model where the joint law is only partially identified.
6. Human expert judgment on an adjudicated subset, with no assumption that the expert is infallible.

All candidates must use the same source material, action budget, latency constraints, decision loss, and observation history. Do not compare scores from different datasets or different loss functions as though they were one leaderboard.

### Metrics

Keep these separate:
- posterior log loss and Brier score;
- calibration (reliability curves, ECE, calibration slope) stratified by dependence class and history depth;
- credible-set coverage and selective risk at matched coverage;
- false-unique rate: confidently selecting a single state when the true state remains ambiguous;
- posterior information inflation relative to the exact joint oracle;
- realized Bayes decision risk and regret, not entropy reduction alone;
- predicted versus achieved EVSI for each selected action;
- action-policy regret against the exact joint oracle at equal resource budget;
- abstention and unsupported-history rates;
- CPU/GPU time, wall time, peak memory, bytes read, and action acquisition cost.

Use source master / performance / performer / recording session as resampling units. Do not treat audio frames, overlapping windows, or repeated model outputs from the same source as independent statistical samples.

### Prospective targets (not achieved results)

- 100% agreement with the exact joint oracle on deterministic finite fixtures.
- Zero posterior change from an exact duplicate or conditionally uninformative repeat.
- Zero unqualified independence fusion.
- 90–98% empirical coverage for nominal 95% credible sets on adequately powered held-out strata.
- At least 20% lower Bayes decision risk than naive marginal multiplication on the preregistered correlated-probe cohort at equal acquisition budget, without increasing false-unique rate.
- No superiority claim without a held-out source/performance split, matched action budget, uncertainty intervals, and independent reproduction.

The 20% target is a falsifiable research target, not a claimed current improvement. The exact oracle is the ceiling for synthetic cases; real-world performance must be judged on held-out observations and the quality of the declared likelihood model.

## 6. Industry and research comparison

Current music-AI systems increasingly combine generation, text-conditioned editing, source separation, captioning, and general audio-language judgment. Recent examples include SAM Audio's promptable text/visual/temporal separation, DeFormer's 12-target music separation report, and Audio-Compass's component-wise audio-text evaluation. These systems address useful perception and creation tasks, but their headline scores do not by themselves establish that an independently selected musical property claim remains warranted after a noisy or incomplete separated stem.

Melothaea should not try to win a source-separation leaderboard by adding another separator. Its differentiator is a measurement-to-claim reliability layer: exact action identity, source ancestry, calibration, dependence-aware sequential updates, property-specific decision loss, and explicit abstention. Compare separators on matched raw audio, then compare the downstream musical claims separately. Report both so a better separator cannot hide a worse property evaluator, and a strong property model cannot hide corrupted input evidence.

### Separation-to-claim bridge (next benchmark tranche)

For each source mixture, retain:
- oracle stem from the known multitrack source;
- separator-estimated stem;
- original mixture;
- distractor stem(s);
- separator prompt, checkpoint, and configuration identity;
- exact source and derived artifact lineage.

Evaluate source isolation (e.g. cSDR / SI-SDR, leakage, completeness, transient preservation) separately from musical property correctness (pitch, onset, event presence, rhythm, timbre, entry/exit). Then measure the incremental downstream damage from estimated stem versus oracle stem. A source-separation score is never a substitute for musical-event truth.

## 7. Review and qualification gates

Before promotion:
1. Run rustfmt, Rust 1.96 compile/tests, strict Clippy, and exact-head hosted workflow.
2. Independently review the action/receipt trust boundary and history-key semantics.
3. Add JSON Schema and cross-language golden vectors for the action-bound request/report.
4. Add deterministic Python reference replay and mutation tests that exercise the same action substitution vectors.
5. Validate the receipt resolver against Mycelix's canonical identity/lineage APIs.
6. Prove that posterior update and any future EVSI calculation use the same frozen conditional law.
7. Keep robust dependence ambiguity and OOD/unmodeled-history states visible; do not replace them with a guessed independence model.

No production integration, real-audio calibration, SOTA victory, or musical correctness claim is made by this research tranche.
