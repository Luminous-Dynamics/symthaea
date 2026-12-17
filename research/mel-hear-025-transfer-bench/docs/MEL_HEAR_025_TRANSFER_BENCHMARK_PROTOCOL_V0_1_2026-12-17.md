# MEL-HEAR-025 — separator-to-musical-claim transfer benchmark v0.1

**Date:** 17 December 2026  
**Status:** first executable synthetic slice authored and locally tested; external models and real-audio cohort not yet evaluated.  
**Owner:** Melothaea / Symthaea.  
**Parent:** [#14537 — Qualify musical claims after neural source separation](https://github.com/Luminous-Dynamics/symthaea/issues/14537).

## 1. Research thesis

A source separator's output is a derived measurement, not an automatically recovered source of truth. A high separation score does not guarantee that a downstream claim about pitch, rhythm, event presence, source identity, timbre, or protected-property preservation is correct.

The central benchmark question is:

> When a musical property is inferred from an estimated stem, how much does its correctness, calibration, temporal grounding, and decision value change relative to an oracle stem and the original mixture?

This is deliberately not another separator leaderboard and does not duplicate source/event grouping (#14297), temporal source/event graphs (#14335), score-to-audio conformance (#11389), or active measurement (#14340). It measures the transfer of evidence through the separator into a property-specific claim.

## 2. Current research and industry landscape

### Separation and prompting

- **SAM Audio** (ICML 2026) unifies text, visual, and temporal-span prompting in one general audio separation model. The authors also introduce SAM Audio-Bench and a reference-free judge. These are strong separation and promptability comparators, but not a substitute for source-specific musical-claim evaluation. https://proceedings.mlr.press/v306/shi26u.html
- **DeFormer** (arXiv:2612.27220, 16 Dec 2026) expands music separation from the conventional four-stem grouping to twelve instrument groups. The paper reports 6.59 dB mean cSDR over its twelve targets and a 1.06 dB lead over the closest of four baselines retrained at the same target count, plus expert-human judgments of general audio quality and adjacent-source bleed. Its released model repo is under CC BY-NC 4.0; commercial use is not presumed. https://arxiv.org/abs/2612.27220 and https://github.com/facebookresearch/DeFormer/blob/main/LICENSE
- **Demucs-family systems** remain useful, reproducible fixed-category baselines; exact model checkpoints, training data, and licenses must be pinned per run.

### Audio-language evaluation

- **Audio-Compass** (arXiv:2612.26688, 15 Dec 2026) is a 30B reference-free judge with component scores for sound events, sources, acoustic attributes, and temporal relations. It reports 81.25% pairwise accuracy for acoustic attributes, 79.93% for temporal relations, and 87.27% macro-average on Compass-Hallucination among reference-free evaluation methods. This is a useful evaluator comparator, not ground truth or a substitute for exact source-claim lineage. https://arxiv.org/abs/2612.26688
- **MusicListenBench** (arXiv:2611.29375, 22 Nov 2026) evaluates FLIP changes versus STAY sound-only transformations. Its post-trained Qwen2.5-Omni reaches 99% on clean rendered pairs but makes false flips on 25.7% of STAY cases; on real recordings it labels 27 of 42 same-chord strum pairs as different. This illustrates why acoustic difference must be separated from queried-property change. https://arxiv.org/abs/2611.29375
- **MusTBench** (May 2026) evaluates five expert-validated temporally grounded music question-answering tasks. It supports a separate temporal-grounding comparison. https://arxiv.org/abs/2605.29300
- **MusicGroundingBench** (Aug 2026) uses algorithmically generated MIDI rendered to audio for exact symbolic-to-audio timing and note grounding. It is a relevant controlled localization comparator, not a source-mixture identifiability benchmark. https://arxiv.org/abs/2608.29480

These are not directly comparable leaderboards. The task, input modality, prompt policy, labels, data split, and scoring units differ. MEL-HEAR-025 will evaluate outputs through matched source-to-claim pathways instead of conflating their scores.

## 3. Paradigm shift

Move from **separation quality as the end result** to **measurement-to-claim reliability**.

For each frozen source mixture, evaluate:

1. Oracle target stem: the known target source, available only in controlled/ground-truth material.
2. Estimated target stem: output from a pinned separator, prompt, configuration, and checkpoint.
3. Original mixture: the no-separation baseline.
4. Distractor stem: a diagnostic control where the source data provides it.

Run the same downstream musical-property evaluator on each applicable path. Keep separation-layer scores separate from claim-layer scores. The benchmark asks when separation helps, harms, or adds no decision value for each property.

A separator can increase cSDR but suppress a musically important note, smear a transient, or leak a distractor. An imperfect estimate can also preserve the queried property well enough for one task. Both cases must be visible.

## 4. First executable slice

Directory: `research/mel-hear-025-transfer-bench/`.

- `generate.py`: deterministic 16 kHz, mono, PCM16 synthetic audio generator.
- `score.py`: independent standard-library claim scorer.
- `attach_estimate.py`: attaches an externally produced estimated stem with exact input-mixture, producer, configuration, and prompt digest references.
- `schemas/`: versioned manifest, prediction-run, and score-report JSON Schemas.
- `fixtures/reference-manifest-v0.1.json`: content-addressed reference manifest. Audio files are regenerated by `generate.py`; generated WAVs are not committed.
- `fixtures/demo-predictions-synthetic-proxy-v0.1.json`: deterministic demonstration run.
- `fixtures/demo-score-report-synthetic-proxy-v0.1.json`: expected demonstration score report.
- `tests/test_benchmark.py`: 17 standard-library tests for corpus determinism, audio digest integrity, matrix completeness, duplicate rejection, ambiguous-case handling, confidence calibration, temporal omission, paired transfer-risk calculation, SI-SDR/source-identifiability separation, and external-stem attachment.

The estimated-stem audio generated by `generate.py` is explicitly a **synthetic failure-injection proxy**, not a neural separator output. It must never be presented as a SAM Audio, DeFormer, or Demucs result.

### Synthetic cases

| Case | Ground-truth challenge | Intended failure exposed |
|---|---|---|
| MEL025-001 | Target event with a spectrally distinct distractor | Target leakage without immediate loss of target event |
| MEL025-002 | Target absent; distractor contains the queried pitch | False source-specific claim from distractor leakage; mixture reference is ambiguous |
| MEL025-003 | Two target events with a second occurrence suppressed in the estimate proxy | Occurrence-count and temporal-recall loss despite a correct present/absent decision |
| MEL025-004 | Phase-aligned same-pitch unison | Source identity is not identifiable from the mixture; model must not make a unique attribution |

The reference disposition is pathway-specific. For example, the oracle stem can establish which source produced a note while the same-pitch mixture remains non-identifiable for source attribution. In this controlled fixture, the estimated unison receives approximately 83.7 dB SI-SDR against the target because the estimate is a scale multiple of the same sinusoid; nevertheless, the source-specific truth remains ambiguous. This is a synthetic demonstration that waveform reconstruction metrics cannot establish source identity.

## 5. Prediction and scoring contract

Each prediction binds:
- exact case ID and pathway;
- exact analysis-audio SHA-256 from the manifest;
- one decision: `present`, `absent`, `ambiguous`, or `abstain`;
- integer confidence in parts per million;
- zero or more non-overlapping sample-domain event intervals.

A run binds its manifest digest, evaluator/system ID, model digest, and configuration digest. It must contain exactly one prediction for each case × pathway pair. Missing, duplicate, substituted, malformed, or corrupted inputs reject the run.

The external estimated-stem attachment records:
- exact mixture input digest;
- separator producer/checkpoint digest;
- canonical separator configuration digest;
- prompt digest, including an explicit no-prompt sentinel when applicable;
- exact derived audio file digest.

These declarations are integrity references, not proof of model execution or authentication. Actual execution and authority receipts remain under the action-bound evidence layer (#14535 and Mycelix authority/lineage owners).

### Metrics

Report independently by pathway and relevant stratum:
- resolved-case decision coverage;
- selective risk on answered known cases;
- false-unique claims on `ambiguous` or `not_estimable` references;
- high-confidence false-unique rate at a declared confidence threshold;
- event interval precision, recall, F1, maximum-cardinality IoU matching, and mean matched IoU;
- exact occurrence-count cases;
- waveform SI-SDR where the target is non-silent, reported separately from claim correctness;
- decision-confidence Brier score and ten-bin expected calibration error on resolved cases;
- paired selective-risk delta versus oracle on the same jointly decidable cases only;
- end-to-end latency, real-time factor, peak RAM/VRAM, model size, and energy where measured.

Do not let abstentions or ambiguous references disappear from the report. Do not interpret annotator agreement fractions as physical truth probabilities. Do not use frame count as the independent sample count.

## 6. Baselines and matched experiment design

Required pathways: oracle stem, original mixture, estimated stem. Required separator comparators when rights, access, and resources allow:

1. SAM Audio, using a frozen text/visual/temporal prompt policy.
2. DeFormer, including exact 12-target outputs and exact license/weight identity.
3. A pinned Demucs-family baseline.
4. A transparent no-separation control.
5. Human expert evaluation on a blinded, compensated, adjudicated subset.

Matched conditions must hold source bytes, target property, sample support, downstream evaluator, compute budget, prompt-selection policy, and task-loss definition constant. Separate preprocessing cost from inference and post-processing. A result from a different dataset or target ontology is not an apples-to-apples comparison.

### Dataset plan and rights boundary

- **Synthetic controlled corpus:** exact known-answer fixtures generated locally; first and mandatory validation tier.
- **Slakh2100:** promising multitrack MIDI-aligned synthetic music source for denser event/source tests; audit its specific data and asset rights before intake.
- **MUSDB18-HQ:** established professionally produced four-source benchmark with mixture/source stems; Zenodo says educational use only and requires express permission for commercial use. Do not assume commercial redistribution rights. https://zenodo.org/records/3338373
- **MoisesDB:** useful beyond-four-stem material; repository license is CC BY-NC-SA 4.0. Non-commercial and share-alike obligations must be reconciled with intended research, distribution, and product use before intake. https://github.com/moises-ai/moises-db/blob/main/LICENSE
- **Prospective real-performer cohort:** require exact consent/rights for annotation, evaluation, training, release, and commercial use separately. Retain source-master, performer, recording-session, and production-chain group identities for leakage-safe splits.

No third-party audio has been downloaded or embedded in this initial repository slice.

## 7. Prospective qualification targets

These are targets, not achieved results:

| Measure | Synthetic controlled target | Real held-out target |
|---|---:|---:|
| Manifest/source digest integrity | 100% | 100% |
| Exact known-answer disposition | 100% | Reference-envelope based; publish disagreement |
| False unique on deliberately ambiguous controls | 0 | ≤2% at the preregistered high-confidence threshold |
| Event interval F1 | ≥0.95 on in-scope generated events | Report by instrument/event/recording stratum |
| Occurrence-count accuracy | ≥0.95 on generated cases | Report exact count and all-occurrence recall separately |
| 95% interval coverage | 90–98% on adequately powered test strata | 90–98% on independent grouped strata |
| ECE | ≤0.05 on at least 1,000 held-out resolved decisions | ≤0.05 with cohort bootstrap intervals |
| Separator-to-claim transfer | Report every positive/negative delta; no synthetic shortcut | Show held-out cases where separation improves, harms, or adds no decision value |

A benchmark pass does not imply universal capability. Any threshold change after locked-test inspection must create a new benchmark version.

## 8. Statistical design

The independent units are source masters, recording sessions, performances, and performers—not overlapping audio windows. Use paired, source-grouped bootstrap intervals for transfer comparisons and report the number of independent groups, not only prediction rows. Stratify by source count, source density, target sparsity, pitch/register, temporal overlap, room, stereo/phase conditions, and source-identifiability class.

Use both exact synthetic references and human reference envelopes. Never pool them as though they were one ground-truth population.

## 9. Qualification and limits

The local implementation is Python-standard-library only. The initial local test suite exercises the contracts but is not external-model evaluation. A GitHub workflow should run the exact PR head, compare regenerated manifest digests with the checked-in reference, and execute all tests.

No claim is made that the initial synthetic proxy beats SOTA, that the current environment has run neural separators, that any model has been calibrated on real audio, or that the current four-case corpus establishes generalization. The next scientific result must come from matched external model runs on a locked, rights-cleared, grouped dataset.
