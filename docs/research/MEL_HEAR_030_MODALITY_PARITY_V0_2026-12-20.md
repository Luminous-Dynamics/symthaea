# MEL-HEAR-030 — Acoustic versus symbolic modality contribution

**Status:** synthetic sidecar contract; exact-head qualification pending  
**Date:** 20 December 2026  
**Parent:** #14613  
**Composes:** #14147, #14028, #13908, #14117, #10417/#14602

## Research question

When an audio-language system answers a musical question, what is the contribution of acoustic evidence versus explicit symbolic/music-text evidence? Does the symbolic input genuinely correspond to the target source, or can an unrelated but similarly formatted transcript elicit the same answer?

The design extends the five-arm MEL-HEAR-009 panel with a companion sidecar. It preserves the exact base panel and calls its existing Rust validator rather than reimplementing it.

## Why this matters now

PianoBench (Bradshaw et al., 2026-11-02; arXiv:2611.03839) reports at most 52.8% on its benchmark for evaluated open audio-language models, while frontier models with chain-of-thought reach up to 93.2% when given music transcripts as text. Its public dataset contains 250 questions from 162 source videos with Pianoteq-rendered MIDI audio, automatic MIDI transcription and MIDI-text. These findings motivate a modality experiment but do not prove natural-performance listening: the audio is synthesized from MIDI, and the transcription is an automatic derived representation. [Paper](https://arxiv.org/abs/2611.03839) · [Dataset](https://huggingface.co/datasets/gclef-cmu/pianobench).

Carone et al. (PMLR 303, 2026) separately compare audio and symbolic MIDI for syncopation scoring, transposition detection and chord-quality identification. They report a substantial symbolic-versus-audio gap and limited rescue from CoT/few-shot prompting. [Paper](https://proceedings.mlr.press/v303/carone26a.html).

## Protocol and estimands

Let each condition yield a binary correctness indicator on a frozen, scorable item. Keep these contrasts separate:

- **Acoustic increment:** `correct(raw_audio) − correct(no_evidence_control)`.
- **Symbolic-text increment:** `correct(music_text_only) − correct(no_evidence_control)`.
- **Yoking penalty:** `correct(music_text_only) − correct(yoked_music_text_only)`.
- **Fusion increment:** `correct(audio_plus_music_text) − correct(raw_audio)`.
- **Oracle gap:** `correct(music_text_only) − correct(oracle_symbolic)`.

A value is -1, 0 or +1 for the one-item known-answer fixture. The fixture demonstrates wiring, not effect size or a population estimate. For ambiguous/not-estimable base references, binary contrasts are absent.

## Text provenance classes

- `synthetic_gold_symbolic`: exact synthetic event/score representation; diagnostic upper bound only.
- `human_transcribed`: human-authored score/text with a separate annotation authority.
- `automatic_transcription`: machine-derived transcription; not ground truth.

Do not pool these strata. A future confirmatory study must preserve the distinction between symbolic oracle, machine transcription, natural recording and MIDI-rendered audio. Known transcription/reference errors must remain flagged. All external datasets require per-purpose rights review before materialization.

## Negative controls

The validator rejects:
- stale/substituted base panel digest;
- target transcript from a different item or source-work lineage;
- yoked text from the target item or target source-work lineage;
- target and yoked transcripts that are the same bytes or outside the frozen token-count tolerance;
- audio evidence in a text-only arm or missing/mismatched audio in fusion;
- model/runtime/prompt/adapter/decoding, question or budget mismatches;
- exposed reference labels or missing evaluation-purpose permission declaration;
- duplicate/missing modality arms.

The report retains the validated #14147 base report and emits the modality outcomes and contrasts. Each arm receipt carries the model/runtime/prompt/adapter/decoding, question/budget, execution, input-context, transcript/source-work, provenance/format, rights-purpose, reference-visibility and audio-manifest digests. It does not produce a unified score.

## Competitive benchmark plan

1. Reproduce PianoBench on its official held-out split, exact data revision, published scorer, model versions and prompt/CoT settings, subject to rights/terms review. Keep Pianoteq-rendered MIDI results separate from original natural piano audio.
2. Add a controlled symbolic/audio bridge with exact symbolic source, multiple independently pinned renderers, and a separate real-recording cohort.
3. Compare raw audio, correct symbolic text, yoked symbolic text, and audio+text under #14028's matched budgets.
4. Split by source work, performer, session, renderer and recording. Treat those clusters as the inference units; never count windows or conditions as independent samples.
5. Report accuracy, coverage, abstention, confidence calibration, false answer leakage, latency, tokens/audio duration and cost separately.

## Prospective targets

- 100% acceptance of valid known-answer matched sidecars.
- 100% rejection of deterministic modality/source lineage mutation controls.
- Zero audio claims credited to text-only arms.
- Zero yoke transcript treated as target-lineage evidence.
- Later real-audio confirmatory target: ≥90% clear-case accuracy with a ≤5 percentage-point false-change rate, reported separately by property and modality; no SOTA claim until matched baselines are reproduced.

## Claim ceiling

The initial sidecar is a deterministic synthetic contract fixture. Its SHA-256 fields bind declared identities, not authenticated provider execution or legal rights. The validator does not inspect transcript bytes, verify external rights/visibility documents, or prove the absence of hidden provider context leakage; those require independent materialization, custody and observation receipts. It does not show that the model hears music, that transcript input is a fair substitute for audio, that an external model improves, or that PianoBench results reproduce here.
