# Melothaea Industry and Research Comparator Snapshot

**Snapshot date:** 2026-11-29  
**Status:** Public evidence register; no Melothaea performance result  
**Owner:** MEL-BENCH-001 / #10417  
**Related:** MEL-DJ-001 / #14239, MEL-DJ-004 / #14272, MEL-DJ-005 / #14279, MEL-DJ-007 / #14269, MEL-DJ-012 / #14387, MEL-DJ-013 / #14415

## 1. Purpose and claim discipline

This document freezes a dated view of the public competitor and research landscape. A vendor feature page is evidence that a feature is documented, not evidence of its quality, reliability or parity with Melothaea. A research paper's reported score is not an executable benchmark unless the inputs, implementation, weights, data rights and evaluation protocol can be reproduced.

Do not claim that Melothaea is better than a product globally. Earn narrowly scoped claims on matched, reproducible tasks and cohorts.

For every vendor experiment record:
- product name, exact application/build version and update channel;
- OS/build, CPU/GPU, device, firmware/driver, sample rate and buffer;
- controller/mixer and audio interface;
- subscription/licence tier and enabled features;
- source-file digests and library snapshot;
- exact workflow, configuration, import/export settings and known limitations;
- screen/event capture where lawful, output artifact digest and independent scoring receipt.

A comparison is NotComparable when product access, feature availability, input assets, control affordances or scoring semantics cannot be matched. Never fill missing measurements with guesses.

## 2. Professional DJ software snapshot

| Product | Dated version evidence | Publicly documented strengths relevant to MEL-DJ | Melothaea test response |
|---|---|---|---|
| rekordbox | 7.2.20, released 19 Nov 2026 | Hardware/PRO DJ LINK ecosystem, stems and vocal-position/cue-personalization workflows in the 7.x line; 7.2.20 release notes specifically add DJM-A7 compatibility and PRO DJ LINK security improvements | Library/metadata round-trip, cue/loop/grid retention, hardware reconnect, stem-role and vocal-position workflow, link/device reliability |
| Serato DJ Pro | 5.1.0 listed as current | Real-time Stems, four-deck mode on supported hardware, 150+ hardware products; Lucid Beatgrids from 5.0 follow changing tempo and place Beat Warp Markers | Variable-tempo phase/drift and manual warp burden, stem operations, controller support/reconnect, cue/loop/library exchange |
| Traktor Pro 4 | 4.5.1 listed as current (9 Jul 2026) | Flexible beatgrids / multiple tempo zones, stem decks, four-deck professional workflow and broad mapping/DVS features | Tempo-zone/phase editing, audio artefacts and parameter-state retention, controller mapping/reconnect, export/library paths |
| Engine DJ Desktop / OS | 5.3.0, released 5 Nov 2026 | Standalone performance ecosystem, stems, third-party playlist import/reimport from Serato, Apple Music/iTunes, rekordbox and Traktor; export is prevented while stem renders are incomplete | Round-trip playlist integrity, explicit metadata-loss reports, stem-render/export interlock, device state and reconnect |

Official release/product references:
- rekordbox 7.2.20: https://rekordbox.com/en/2026/11/rekordbox-v7220-release-information/
- rekordbox release history: https://rekordbox.com/en/support/releasenote/
- Serato DJ Pro 5.1.0: https://serato.com/dj/pro/downloads
- Serato Lucid Beatgrids / fixed-flexible grids: https://support.serato.com/hc/en-us/articles/17557222838543-Fixed-and-Flexible-beatgrids
- Serato product capabilities: https://serato.com/dj/pro
- Traktor Pro 4.5.1: https://community.native-instruments.com/discussion/43/official-update-status-traktor-pro-4-current-version-4-5-1
- Engine DJ 5.3.0 release notes: https://support.enginedj.com/support/solutions/articles/69000885060-engine-dj-5-3-release-notes
- Engine DJ downloads/current release: https://enginedj.com/downloads

### Interpretation

- Variable tempo tracking is an incumbent capability, not a Melothaea novelty. Serato Lucid Beatgrids explicitly follows moving tempo, adds Beat Warp Markers, and supports flexible analysis for live recordings, vinyl rips and drummer-performed material.
- Stems are now common across the professional market. Melothaea must compete on role-aware quality, bleed/fullness, preservation, explainability and edit consequences, not merely on a four-stem UI.
- Hardware compatibility is an ecosystem and support-matrix problem. A MIDI mapping demo does not establish plug-and-play parity, jog-wheel/scratch behaviour, hot-plug recovery, low latency or support for all controllers.
- Library migration is a product-quality requirement. Import success is not enough; compare round-trip semantics and disclose every unsupported/lost field.
- The exact 7.2.20 / 5.1.0 / 4.5.1 / 5.3.0 versions are the frozen comparison anchors for this snapshot. Re-check vendor release pages before subsequent reports.

## 3. Research comparators

### MixWeaver — ISMIR 2026

MixWeaver formulates DJ transitions as optimization over stem-wise gain trajectories. Its candidate construction combines stem-specific templates and musically aligned windows; its objective considers overlap, gain smoothness and energy stability, and its search uses a genetic algorithm. The paper reports more than 2,000 transition pairs and listening preference over a rule-based baseline.

Post-review limitations disclosed by the authors include no direct DJtransGAN comparison, emphasis on smooth intro/outro blending (so hard cuts and abrupt transitions can be penalized by smoothness), a non-MUSHRA listening study, a non-public personal-library dataset, and no joint EQ/stem optimization.

Melothaea replication rule:
- Reproduce only where the implementation, weights, data rights and parameters are available.
- Otherwise call it a disclosed method reconstruction, list every deviation, and never label it exact reproduction.
- Compare matched transition families; do not use one universal smoothness objective.
- Measure edit/intent preservation and hard constraints separately from preference.

Reference: https://ismir2026program.ismir.net/poster_428.html

### DJtransGAN — ICASSP 2022

DJtransGAN is a learned transition-generation comparator based on a GAN that models EQ and fader trajectories from DJ-mix examples. It is useful as an older learned baseline where an executable implementation, model weights, licences and compatible evaluation assets permit a reproducible run.

Melothaea must differentiate through explicit musical intent, joint-scenario uncertainty, controlled counterfactual interventions and evidence receipts—not merely by substituting one transition generator for another.

Reference: https://arxiv.org/abs/2110.06525

### MVSep Quality Checker — TISMIR 2026

The MVSep Quality Checker introduces Bleedless and Fullness to capture different source-separation failure modes:
- Bleedless: unwanted non-target material in the separated stem.
- Fullness: target-source content missing from the separated stem.

These are complementary to SDR/SI-SDR. Stem qualification should also measure reconstruction residual, transient preservation, phase/stereo coherence, musical-role/event accuracy, latency and resource costs.

Reference: https://doi.org/10.5334/tismir.366

## 4. Estimator and music-understanding baselines

### Beat/downbeat tracking

MIREX 2026 JSIR baseline values are reference points for a specific cohort, not generic thresholds:
- Beat This! beat F1: 94.70
- Beat This! CMLt: 83.50
- Beat This! downbeat F-measure: 87.27
- JSIR cohort: 260 jazz recordings.
- Seven recordings overlapping the Beat This!/CASM training material were removed.
- Only annotated valid regions are scored; each region is evaluated independently and weighted by its duration.

Keep all eight beat metrics separate; retain downbeat precision/recall/F-measure separately. Do not tune on locked test data. Confirm the exact JSIR segment adapter and trim semantics before claiming equivalence.

References:
- Beat tracking: https://music-ir.org/mirex/wiki/2026:Audio_Beat_Tracking_Results
- Downbeat estimation: https://music-ir.org/mirex/wiki/2026:Audio_Downbeat_Estimation_Results

### Key and harmonic understanding

MIREX 2026 Audio Key Detection reports a separate JSIR cohort with multiple metrics, including weighted symmetric/asymmetric scores and exact-key correctness. It includes MusicFM-MLP, Chord-LLM, ChordyV-Key and other entries. This is an adjacent feature for transition planning, but key accuracy alone must not be treated as a transition-quality score or a complete model of harmonic compatibility.

Reference: https://music-ir.org/mirex/wiki/2026:Audio_Key_Detection_Results

## 5. Melothaea comparative benchmark protocol

Do not collapse the following into one competitive score.

| Scorecard | Matched task | Measures | Owner |
|---|---|---|---|
| Beat/downbeat and tempo maps | Same lawful tracks, source-master split, grid correction task | F1, Cemgil, P-score, CMLc/t, downbeat F/PR, local tempo error, phase drift, reacquisition time, abstention/calibration | #14269 |
| Stem integrity | Same source and exact stem target | SDR/SI-SDR, Bleedless, Fullness, reconstruction, transient/stereo/phase, role accuracy, runtime/cost | #14272 |
| Transition quality | Same track pairs, transition windows, intent and loudness | Hard contract violations, intent attainment, blind preference/no-preference, musical continuity, technical artifacts, corrections | #14272 |
| Decision justification | Same candidates, joint hypotheses, loss, actions and resource budgets | False-safe rate, exact disposition, robust/conditional coverage, abstention, oracle regret, EVSI calibration | #14387 |
| Intervention isolation/effects | Same baseline plan, source, evidence, renderer and one-control delta | Exact path isolation, protected state, predicted-vs-observed effect sign/magnitude and uncertainty | #14415; rendered effect owner #14272 |
| Set trajectory | Same library, prompt, set duration and declared intent | Hard feasibility, trajectory intent, diversity, novelty, preference, correction burden, search cost | #14275 |
| Copilot/agency | Randomized matched DJ task arms, including yoked replay | Causal improvement, correction time, workload, agency, ownership, veto/undo, appropriate abstention | #14274 |
| Native reliability | Named OS/device/driver/controller/sample-rate/buffer profile | Xruns, p99/p99.9 callback time, latency/jitter, reconnect, stale-command rejection, two-hour soak | #14279 |
| Library interoperability | Same source library and import/export cycles | Field-level preservation, idempotence, unsupported-field declarations, orphan detection, user-visible migration receipts | #14239 / integration owner |

### Initial leadership gates (prospective targets)

- Zero false-safe robust decisions on exhaustive synthetic joint-scenario fixtures.
- Exact 100% one-control intervention isolation on known-answer cases.
- Zero hidden hard-invariant regressions in synthetic transition/edit oracles.
- At least 95% held-out effect-sign accuracy only after the effect domain and metric units are frozen; use per-family confidence intervals.
- No human-preference superiority claim unless the lower 95% cluster-aware confidence bound clears a matched baseline on a held-out DJ/track/session cohort.
- Zero unexplained metadata loss for fields Melothaea explicitly declares supported; unknown/unsupported fields must be reported rather than silently discarded.
- Zero xruns in a preregistered two-hour soak for each named device profile; this is a target, not current evidence.
- Do not claim global SOTA from synthetic exact-truth, one cohort, one transition family or a proprietary platform comparison without matched access.

## 6. What would constitute defensible SOTA?

A narrow SOTA claim should identify:
1. The exact task and population.
2. The test split and leakage controls.
3. The comparator implementations/versions/configurations.
4. The metric definitions and aggregation semantics.
5. The candidate/search/compute budget.
6. The preregistered statistical comparison and confidence intervals.
7. The known exclusions and unsupported operating domains.

Possible leadership claims to earn:
- safer, better-calibrated transition qualification at equal or greater useful coverage;
- more accurate intervention effect predictions under beat/phrase/stem uncertainty;
- higher intent attainment across hard cuts, vocal handoffs, drops, blends and ambient bridges;
- lower correction burden while preserving DJ agency;
- improved bleed/fullness trade-offs for DJ-relevant stems;
- more reliable library migration with explicit loss accounting;
- reproducible, hardware-qualified performance on named device profiles.

The objective is not to claim that commercial products do not offer a feature. It is to demonstrate better outcomes on rigorously matched tasks while preserving professional reliability.

## 7. Claim ceiling

This document is a public-evidence snapshot and proposed comparison protocol. It does not report Melothaea benchmark scores, verified parity, feature-level superiority, live compatibility, or SOTA. Any future update must replace this snapshot date and retain the historical record.
