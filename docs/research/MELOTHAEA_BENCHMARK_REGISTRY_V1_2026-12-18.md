# Melothaea benchmark registry v1

Owner: [MEL-BENCH-001 / #10417](https://github.com/Luminous-Dynamics/symthaea/issues/10417)  
Date: 2026-12-20

## Paradigm shift

Benchmarks are evidence contracts, not leaderboard rows. Every comparison should bind task, dataset, split, rights, scorer, metric and denominator, model, preprocessing, prompt/retry policy, resource budget, actual resource observations and claim ceiling.

The registry separates:
1. Benchmark profile and protocol.
2. Exact execution receipt.
3. External research benchmark catalog.
4. Commercial product capability catalog.

Paper-reported, maintainer-verified, independently reproduced and protocol-only results remain distinct. Product capabilities are never numeric benchmark scores.

## Current comparator priorities

MusicListenBench: separate clean-pair accuracy, sound-only STAY false-flips, and real-performance judgments.

TAG-Bench: separate mIoU, Recall@IoU>=0.7 and one-to-many count accuracy.

MusTBench and MusicGroundingBench have distinct task families and reference regimes; synthetic symbolic alignment is not real-performer generalization.

Lyria 4 (announced 2026-12-15) and Suno Studio 2.0 are product comparators, not benchmark score rows.

## Additional fail-closed details

- External extension and official benchmark profiles both require source URL and publication date.
- Permitted rights purposes must be unique; a status of evaluation-only does not permit evaluation unless that purpose is explicitly included.
- Product identifiers must be unique and product capabilities non-empty.
- Dates are calendar-validated (including month length and leap years), not just shape-validated.

## Acceptance

- Wrong profile, split, scorer and policy substitutions reject.
- Missing required resource observations are not zero.
- Actual resource overruns reject.
- Failures, timeouts and abstentions remain visible without score artifacts.
- External evaluation is blocked until rights purpose permits it.
- Product capabilities cannot enter numeric leaderboard aggregates.

## Claim ceiling

The registry creates reproducible metadata and fail-closed validation controls. It does not prove model superiority, authenticate provider execution, establish annotation reliability or replace external benchmark-native scorers.

 
## December 18, 2026 research refresh

The comparison ledger now includes three new, distinct comparator classes:

- **SAM Audio (ICML 2026):** general audio separation with text, visual and temporal-span prompts; it introduces a human-labeled real-world separation benchmark. Keep it separate from music-only instrument separation and downstream property-claim transfer. [PMLR paper](https://proceedings.mlr.press/v306/shi26u.html)
- **DeFormer (arXiv:2612.27220, December 16):** a 12-target instrument-family separator reporting 6.59 dB mean cSDR and a 1.06 dB lead over the closest of four baselines retrained at the same target count. These are paper-reported separator metrics, not claim-transfer results. [Paper](https://arxiv.org/abs/2612.27220) · [Official implementation and checkpoints](https://github.com/facebookresearch/DeFormer)
- **Audio-Compass (arXiv:2612.26688, December 15):** a reference-free 30B audio-text evaluator with separate sound-event, source, acoustic-attribute and temporal-relation judgments. It reports 81.25% acoustic-attribute and 79.93% temporal-relation pairwise accuracy, with an 87.27% macro-average on Compass-Hallucination. This is a judge benchmark, not direct music-model accuracy. Its synthetic-reference supervision makes independent judge-bias testing especially important. [Paper](https://arxiv.org/abs/2612.26688)

Lyria 4 changes the product comparison. Google describes timestamped section plans with tempo, instrumentation, style and lyrics, audio-reference conditioning, humming-to-instrument workflows, targeted stem replacement, and section/lyric edits up to five minutes. This reinforces our product thesis: Melothaea should verify whether a chosen edit preserved the user's declared musical invariants, rather than trying to win only on generation features. [Lyria 4 launch](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/lyria-4/)

### What this means for our benchmark design

The 2026 frontier now suggests four separate evaluation planes:

1. **Separation quality:** source reconstruction, leakage, omission, adjacent-source bleed and multi-stem recombination.
2. **Musical understanding:** property-relative identity, temporal grounding, event enumeration, query-specific claim correctness and calibrated abstention.
3. **Evaluator quality:** whether an automated judge detects acoustic, source and temporal errors, including when its own supervision is synthetic or model-generated.
4. **Creative control:** whether generated/edit outputs obey timestamped plans, stem-level intent and protected-property constraints.

Do not combine these four planes into a single score. The new #14543 transfer benchmark bridges planes 1 and 2; the catalog keeps plane 3 and product capability references distinct.


### December 20, 2026 modality-parity refresh

The external catalog now records three additional independent comparators:

- **PianoBench** (arXiv:2611.03839, November 2, 2026): 250 human-verified questions from 162 instructional videos. It exposes a critical modality contrast: the paper reports at most 52.8% for evaluated open-weight audio-language models, versus up to 93.2% when frontier models receive music transcripts as text. The public dataset package contains Pianoteq-rendered WAV, automatic MIDI transcription and MIDI-text, and flags known errors. Keep source-separated audio, MIDI-rendered audio, MIDI-text and no-music conditions separate; never call the text score an audio-perception result. [Paper](https://arxiv.org/abs/2611.03839) · [Dataset](https://huggingface.co/datasets/gclef-cmu/pianobench)
- **BASS** (arXiv:2602.04085, February 3, 2026): 12 tasks across structural segmentation, structural lyrics transcription, musicological analysis and artist collaboration. The paper reports 2,658 questions, 1,993 songs and more than 138 hours. The current dataset mirror reports 2,558 rows, so an independent reproduction must pin and reconcile the exact release/configuration and denominator. The dataset is evaluation-only and task-level audio access differs by config. [Paper](https://arxiv.org/abs/2602.04085) · [Dataset/code](https://github.com/minjang10/bass_music_benchmark)
- **MUSE** (arXiv:2510.19055; ICASSP 2026): ten fundamental music-perception and auditory-relational tasks, with a reported human baseline of 200 participants. Preserve native task strata; do not treat the participant count as benchmark-item count. Its stimuli are separately licensed for non-commercial evaluation/research and not for model training. [Paper](https://arxiv.org/abs/2510.19055) · [Dataset/code and license](https://github.com/brandoncarone/MUSE_music_benchmark)

These comparisons strengthen the MEL-HEAR-030 design: report acoustic contribution, symbolic-text reasoning, wrong-item yoking and audio+text fusion separately. A modality gap is not one metric, and symbolic reasoning is not evidence of listening.


### DeFormer release checkpoint detail (20 December 2026)

The catalog now carries the distinct official v1.0.0 checkpoint table from the [DeFormer release README](https://github.com/facebookresearch/DeFormer), rather than leaving the 6.59 dB abstract result as the only number.

| Checkpoint | Internal artist-disjoint held-out cSDR | MoisesDB test cSDR |
|---|---:|---:|
| DeFormer paper | 6.56 dB | 4.40 dB |
| Paper + adversarial fine-tuning | 6.96 dB | 4.62 dB |
| DeFormer-S | 7.36 dB | 4.93 dB |
| DeFormer-M | 7.88 dB | 5.29 dB |

The MoisesDB result averages **11 scoreable targets** because the split contains no sitar. The release README defines cSDR using museval one-second chunks, the median per stem and mean across scoreable stems. It reports an H100 80GB evaluation environment with Ubuntu 24.04.3, Python 3.12.16, PyTorch 2.15.0+cu132 and CUDA 13.2.

The paper abstract separately reports 6.59 dB and +1.06 dB over its closest same-target-count retrained baseline. We retain the abstract and release README figures as separate source-level claims rather than silently selecting one. These source separation metrics do not score musical-claim correctness or stem-edit preservation. The official repository is CC-BY-NC 4.0; do not treat the checkpoint as cleared for commercial use absent a separate license.

This detail makes the comparison requirements for #14620 explicit: report source separation cSDR, source/role identifiability, downstream edit adherence, protected-stem preservation and final musical-query correctness as separate outcomes under their own resource and rights contracts.
