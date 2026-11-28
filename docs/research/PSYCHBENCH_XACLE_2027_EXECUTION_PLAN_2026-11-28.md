# PsychBench / XACLE 2027 execution plan
Date: 2026-11-28
Status: protocol and source adapters implemented; dataset acquisition, model experiments and submission remain pending.

## Executive decision

Use XACLE 2027 as the near-term external alignment test, but do not treat it as merely another leaderboard score. The actual research question is:

> Can a human-alignment evaluator trained on known audio-generation systems preserve rank and score calibration on a genuinely unseen generation system, while retaining useful performance across listener disagreement and prompt families?

The 2027 challenge's intended shift is explicitly from seen-generation systems to unseen-generation systems. A high random-split score is not enough. The core internal validation must hold out entire `model_id` groups, and the blind evaluation path must not depend on a test generator ID that is not supplied.

The public challenge website lists:
- training/validation data and baseline release: 24 September 2026;
- evaluation data release: 19 November 2026;
- predicted-score CSV, system-description YAML and technical-report PDF deadline: **3 December 2026**;
- results: 17 December 2026.

The deadline and exact deliverables must be rechecked against the official site immediately before submission. The page does not document exact output CSV headers, YAML schema, or all 2027 task rules.

## Dataset contract now visible in the challenge organization

### 2027 development repository

[XACLE_Challenge_2027_development_dataset](https://github.com/XACLE-Challenge/XACLE_Challenge_2027_development_dataset) states that it inherits the 2026 dataset and adds the synthesis-system ID and name for each generated audio item.

Its README gives:
- 7,500 train audio–text pairs;
- 3,000 validation pairs;
- an inherited 3,000-pair test directory;
- 11-point human semantic-alignment scores in [0, 10];
- four individual listeners per train/validation pair and eight on its listed test split;
- `model_id` and `model_name` per synthesized audio item;
- per-item average files in addition to listener-level rows.

The long-form fields it enumerates are `wave_file_name`, `text`, the human score, `listener_id`, `model_id`, and `model_name`. The README says “4 columns” but then enumerates six, and describes the score field semantically without giving its literal CSV header. Therefore:
- `parse_xacle_2027_development_csv` requires the score-header token as explicit input;
- once the data is acquired, inspect the actual CSV header before configuring the adapter;
- retain the original listener rows, model IDs/names, item IDs, text, and file hashes;
- never infer a model ID from the audio content or a model name from the prompt.

### 2027 blind evaluation repository

[XACLE_Challenge_2027_evaluation_dataset](https://github.com/XACLE-Challenge/XACLE_Challenge_2027_evaluation_dataset) states that the blind evaluation set contains **4,000** audio–text pairs. Its `evaluation.csv` contains exactly:
- `wave_file_name`;
- `text`.

It does not expose human scores, listener IDs, or generation-model IDs. The 4,000-pair evaluation repository is separate from the development README's inherited 3,000-pair 2026 test directory. Do not conflate those two denominators.

Both repository READMEs say to request the payloads by emailing `dataset@xacle.org`:
- development: subject `Download development dataset`;
- evaluation: subject `Download evaluation dataset`.

The repositories surfaced README files but the dataset payloads were not available through the public file inspection used for this source work. No dataset has been downloaded, hashed, licensed, parsed or scored in this execution. Obtain written terms/licence and verify the actual archive and CSV schema before experiment execution.

## Current Symthaea implementation

The research branch `research/psychbench-vnext-2026-11` now includes in `benchmarks::music_alignment`:

1. `parse_xacle_2027_development_csv`: reads individual human scores, listener IDs, item IDs, text, model IDs and names; score scale is explicitly validated as 0–10.
2. `join_xacle_2027_predictions`: performs an exact item-ID join; preserves individual listener rows and distinct item-consensus targets with listener counts and generator provenance. The join does not require at least two items per generator; statistical scoring applies its own minimum sample-size checks later.
3. `score_music_alignment_rater_rows`: evaluates every listener×item observation; it never replaces the panel with a mean.
4. `score_music_alignment_consensus`: separate item-mean evaluation path for official-style aggregate scoring.
5. `parse_xacle_2027_evaluation_csv`: accepts exactly the two published blind-evaluation columns and rejects extra label/provenance fields.
6. `render_xacle_prediction_csv`: writes predictions in evaluation-item order and requires caller-supplied output column headers. The official 2027 page says CSV but does not publish the exact header contract.
7. Leave-one-generator-out folds constructed directly from raw `model_id` reference rows before predictions exist; generator-balanced macro reporting, worst-generator SRCC, SRCC, Kendall tau-b, Pearson/LCC, MAE, MSE and RMSE.

The generic grouped split machinery and the XACLE-specific metadata parser are separate: XACLE `model_id` is the held-out generation-system unit. If the source contains prompt variants, exact prompt IDs or a frozen text-family mapping must also be used to prevent semantically near-identical prompts crossing validation folds.

## Experiment protocol

### Track 0 — acquisition and frozen manifest

Before training:
1. Request both archives using the exact subjects above.
2. Capture the organizer's written licence/terms, permitted use, storage and redistribution restrictions.
3. Verify the six development fields and the actual score-column spelling; do not assume the README's “4 columns” is correct.
4. Record SHA-256 for each archive and every CSV; record download date, source repository, terms, and original filenames.
5. Store audio by content-addressed immutable ID. Do not include audio content or listener labels in prediction-side evaluation metadata.
6. Confirm whether the inherited 3,000-item labelled test directory is permitted for any 2027 research use. Default to quarantine; do not use it for model selection.
7. Request/confirm the official submission CSV column names, numeric scale, system-description YAML schema, and 2027 rules for pretrained models and external data. The public overview is insufficient to infer them.

### Track 1 — reproduce the 2026 historical protocol

This is a pipeline validation, not a claim on the 2027 task:
- reproduce the 2026 official BYOL-A + RoBERTa baseline on the original 2026 train/validation/test release;
- reproduce the official scorer exactly;
- report SRCC, Kendall tau-b, LCC/Pearson and MSE;
- keep the 2026 seen-generator result separate from the 2027 unseen-generator result.

The 2026 official paper reports:
- best test SRCC: Sun_NPU_01, **0.6402**;
- best reported test Kendall tau: **0.6873**;
- best reported test LCC: **0.4612**;
- the same system's test MSE: **3.0111**;
- official baseline test SRCC: **0.3345** (validation SRCC 0.3844);
- TMU's third-place test SRCC: 0.6327.

These are references for the 2026 seen-generator task only. They are **not directly comparable to 2027 unseen-generator performance**.

### Track 2 — generator-held-out development evaluation

Primary split unit: `model_id`, not CSV row and not randomly sampled audio.

Recommended evaluation:
- construct one outer leave-one-generator-out fold for every distinct `model_id`;
- within each outer training pool, use a second generator-grouped validation split for hyperparameter and checkpoint selection;
- never use the held-out outer generator for early stopping, feature selection, prompt engineering, pseudo-label selection or threshold tuning;
- keep every listener rating for an audio item in the same fold;
- group exact/near-duplicate prompt families when metadata permits; if prompt-family identity is unavailable, generate a frozen, auditable similarity-cluster manifest and run sensitivity analyses with stricter grouping;
- publish per-generator results, generator-macro means, worst-generator results and confidence intervals; do not publish only a pooled correlation.

Do not treat a generator-balanced macro mean as an uncertainty interval. The confidence design must resample at the actual independent units (generator, item/prompt family and listener, as appropriate). Report the number of independent generators explicitly; with few generators, acknowledge wide uncertainty and do not overstate inferential strength.

### Track 3 — two target definitions

Run both of these, labelled distinctly:

**A. Listener-level generalization**
- one row per listener×item rating;
- one prediction per item joined to all listener rows;
- Brier/proper-score and calibration can be added if predictions represent a calibrated rating distribution; correlation/MAE/MSE describe point predictions against individual listeners;
- report disagreement dispersion and listener-level error by generator.

**B. Official-style consensus target**
- average listener scores per item exactly as the official scorer specifies;
- one item contributes one target;
- compute SRCC as the primary rank metric, plus Kendall tau-b, LCC/Pearson and MSE;
- retain listener counts and the original individual rows alongside the consensus output.

Do not compare a rater-row score from one model to a consensus score from another. Do not select one estimand after seeing which makes the model look better.

### Track 4 — model and ablation ladder

Run in ascending complexity, with identical folds and prediction artifacts:

| Stage | Model | Question |
|---|---|---|
| 0 | mean / linear / ridge / SVR baselines | Is any representation better than simple regression? |
| 1 | official BYOL-A + RoBERTa baseline | Can the 2026 baseline be reproduced? |
| 2 | frozen CLAP audio/text embeddings + linear/MLP head | Does a cross-modal embedding improve transfer? |
| 3 | frozen BEATs or MuQ audio features + strong text embeddings | Does richer perception improve unseen-generator transfer? |
| 4 | cross-attention/late-fusion ranking-regression head | Does explicit interaction add value beyond concatenation? |
| 5 | group-robust training (GroupDRO / leave-one-generator-out ensemble) | Does optimization reduce worst-generator collapse? |
| 6 | audio-language model / teacher pseudo-label experiments | Is the extra complexity worth the resource and external-data constraints? |

Given limited local VRAM, start with frozen feature extraction, cached embeddings and small fusion/regression heads. A 594M-parameter audio-language model is a comparator/teacher candidate, not the first implementation target. Keep model training experiments outside the production Rust evaluator; the data contracts, fold manifests, scorers, checksums and reports remain Rust-first and reproducible.

Important model-design controls:
- never feed `model_id` or `model_name` as prediction features in the unseen-generator task;
- use generator metadata only for splitting, diagnostics and group-robust training;
- separate text-only, audio-only, audio–text fusion, and metadata-only diagnostic baselines;
- train a metadata-only leakage control: if it scores well, the split or data pipeline may leak generator identity;
- include audio-duration, volume/loudness, codec/sample-rate, prompt length and genre/topic controls;
- use augmentations that weaken trivial generator fingerprints without destroying semantic audio content;
- freeze model selection before generating predictions for the 4,000 blind evaluation items.

### Track 5 — anti-Goodhart and stress tests

Required controls:
- shuffle human labels within generator and confirm signal collapses;
- shuffle generator labels and confirm held-out partitions change exactly as expected;
- train a `model_id`-only shortcut and confirm it cannot run in the blind evaluation feature set;
- compare random, mean, text-only and audio-only baselines;
- evaluate leave-one-generator-out separately from leave-one-prompt-family-out;
- check performance under prompt paraphrases, prompt-length shifts, audio-duration shifts and loudness normalization;
- test duplicated wave IDs, duplicate listener rows, inconsistent model IDs/names, missing scores and malformed CSV files;
- test that an omitted prediction, extra prediction or reordered evaluation file cannot alter the item-to-score mapping;
- run one scorer mutation per primary metric (wrong rank direction, wrong tie handling, accidental row-weighting, swapped IDs, dropped listener rows) and confirm tests detect it.

## SOTA comparison and prospective targets

Historical anchors (not current Symthaea results):
- 2026 XACLE test SRCC top: 0.6402 (seen generator systems);
- 2026 XACLE baseline test SRCC: 0.3345;
- 2026 official metrics: SRCC primary, Kendall tau, LCC and MSE.

Prospective 2027 objectives:
1. Beat the official 2027 baseline on the exact blind unseen-generator protocol, with the 95% interval for the improvement excluding zero if the challenge offers sufficient independent evaluation units.
2. Aim for SRCC ≥0.65 as a stretch target, explicitly not as a directly comparable 2026-to-2027 SOTA claim.
3. Improve Kendall tau-b and LCC without materially worsening MSE; report all metrics.
4. Beat the baseline on every held-out development generator if feasible, and at minimum report the worst-generator regression clearly.
5. Demonstrate robust rank transfer under prompt-family holdouts and listener-preserving evaluation.
6. Quantify gains per training compute / model size, not only absolute score.

Do not claim SOTA based on a validation set, a single seed, a random row split, or the 2026 test leaderboard. A 2027 result needs the official scorer, sealed blind predictions, a complete system YAML/technical report, and external reproducibility.

## Submission-readiness checklist

- [ ] Development and evaluation archives obtained with organizer terms.
- [ ] SHA-256 manifests and a dataset licence/provenance record.
- [ ] Exact development CSV score header verified against actual files.
- [ ] Exact 2027 submission CSV schema confirmed with organizers.
- [ ] 2027 pretrained/external-data rules confirmed.
- [ ] Frozen `model_id` and prompt-family split manifests.
- [ ] 2026 reproduction complete and labelled as historical.
- [ ] 2027 leave-one-generator-out cross-validation complete.
- [ ] Model and shortcut ablations complete.
- [ ] Rater-level and consensus-level reports both generated.
- [ ] 4,000-item evaluation CSV ingested without labels or generator IDs.
- [ ] One prediction per evaluation ID; exact coverage and source order verified.
- [ ] System-description YAML matches official schema.
- [ ] Technical report describes splits, external data, metrics, uncertainty, limitations and compute.
- [ ] Frozen prediction CSV and artifact checksums independently verified.

## Current implementation/evidence status

| Work item | Status |
|---|---|
| Generic rater-preserving music scoring | Source implemented; 27 source-level tests written, not executed |
| Generator-balanced and leave-one-generator-out protocol | Source implemented; tests written, not executed |
| XACLE 2027 development-reference CSV parser | Source implemented against public README schema; literal score header still needs verification |
| Exact item-level prediction join | Source implemented; tests written, not executed |
| Blind 4,000-item evaluation parser | Source implemented against public README schema; tests written, not executed |
| Item-order-preserving prediction CSV renderer | Source implemented; official output header still unknown |
| Dataset downloads, checksums and licence record | Pending organizer email/download |
| Model training, ablations and blind predictions | Not started |
| Official 2027 submission | Not prepared or submitted |

This plan deliberately distinguishes source implementation from executed tests, downloaded data, empirical results and a challenge submission.
