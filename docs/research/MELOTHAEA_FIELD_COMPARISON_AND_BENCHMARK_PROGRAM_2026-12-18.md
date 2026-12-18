# Melothaea auditory research: field comparison and competitive protocol

**Snapshot date:** 2026-12-18  
**Status:** research comparison and prospective test plan; no external model execution is claimed.

## Executive conclusion

The competitive opening is not to outbuild every general audio model or to claim a better universal music embedding. It is to make musical claims falsifiable, query-relative, uncertainty-aware, and economically testable.

The field already has strong components:
- SAM Audio is a multimodal general-audio separator with text, visual, and temporal-span prompts, evaluated across speech, sound, music, and instrument-separation tasks (ICML 2026).
- DeFormer is a new 12-target music separator preprint (2026-12-16), reporting 6.59 dB mean cSDR and a 1.06 dB margin over the closest of four baselines retrained at the same target count.
- MusicListenBench isolates melody, harmony, timbre and tempo comparisons using FLIP/STAY examples; it exposes that detecting a difference and knowing whether that difference matters are separate capabilities.
- PitchBench, MUSE and HMU-Bench show that audio pitch hearing, relational reasoning and full-track question answering are not interchangeable, and that strong symbolic scores do not predict strong listening.

The Melothaea opportunity is the layer above individual models: given a question, determine what evidence is sufficient, which transformations should preserve or change the answer, whether the answer is identifiable among plausible explanations, what measurement is worth acquiring next, and when the system must abstain.

## Current research and industry comparison

| System / benchmark | What it measures or provides | Useful evidence | What it does not establish for Melothaea |
|---|---|---|---|
| SAM Audio (ICML 2026) | Promptable general-audio separation using text, visual, and temporal span prompts | Strong current separator comparator; broad source and in-the-wild evaluation | Correct answer to a musical-property question; calibrated source identity; proof that a stem is the only explanation |
| DeFormer (2026-12-16 preprint) | 12-target music source separation | Fine-grained instrument group separation; reported held-out cSDR and expert listening | Query-specific musical-claim accuracy, identifiability, or calibrated uncertainty |
| MusicListenBench (2026) | Paired melody/harmony/timbre/rhythm FLIP and STAY listening | Direct test of whether systems ignore nuisance changes while detecting meaningful edits | Full source attribution or proof-carrying causal explanations |
| PitchBench (2026) | 28 pitch-hearing experiments across absolute/relative pitch, sequences, chords and acoustic conditions | Fine-grained pitch failures across sources, note durations, noise and response forms | Complete harmony, scene understanding or uncertainty certification |
| MUSE (ICASSP 2026) | 10 perception and auditory relational-reasoning tasks; comparison with 200 people | Model-specific variation and persistent gaps to music experts | Long-horizon source/event provenance or decision-theoretic action selection |
| HMU-Bench (2026) | Audio plus symbolic notation; global/local and easy/hard task levels | 460 audio question pairs over 92 full tracks per language; notation and audio rankings diverge; event-level grading catches octave errors | A clean real-recording benchmark of source identity; all audio examples are Suno-generated |
| TAG-Bench (2026) | Temporal audio event localization and occurrence-count reasoning | 1,750 human-verified queries / 149.5 hours; best reported mIoU 31.2 and R@0.7 21.5%; repeated-event count accuracy peaks at 13.2% | Music-specific identity and causal source claims |
| MOSS-Music / Music Flamingo | Broad music question-answering and description | Broad semantic baseline and useful model comparators | Fine-grained perceptual correctness, invariance, calibrated claims, or exact lineage |

### Important reported findings

1. **Separation is not understanding.** SAM Audio's published work reports state-of-the-art general separation performance, including music and instrument tasks. DeFormer reports 6.59 dB mean cSDR over 12 target groups and a 1.06 dB lead over the closest of four same-target-count baselines. These are separation results, not evidence that the resulting stems uniquely identify the musical fact in a question.
2. **Hearing a change is not knowing whether it matters.** MusicListenBench separates FLIP edits (the queried musical property changes) from STAY edits (the sound changes but the queried property should remain). Its latest paper reports a post-trained model with 1.9% FLIP miss rate but 25.7% false flips on STAY; it also reports 27/42 same-chord two-strum pairs incorrectly called different on real recordings. These are benchmark-specific paper results, not universal industry rates.
3. **Pitch is a primitive, not a solved capability.** PitchBench spans 28 controlled experiments and reports unstable pitch perception across source, duration, noise, time stretching and response format.
4. **Symbolic and audio competence diverge.** HMU-Bench reports 460 audio question pairs on 92 Suno-generated recordings and no evaluated omni model averaging above 1.4/4 on audio; it also reports weak ranking correlation between notation and audio, and octave errors missed by LLM grading.
5. **Temporal localization is its own capability.** TAG-Bench reports 31.2 mIoU and 21.5% recall at IoU ≥0.7 for its leading evaluated model; RefTAG (2026-10-12) later reports 38.50 TAG-Bench mIoU and gains from explicit count/boundary revision. This is an adjacent, not music-only, task: it is a strong reference for timestamp and occurrence enumeration, not a directly comparable score for musical claims.\n6. **Human judgment must be measured, not assumed from a proxy metric.** MUSE compares four models with 200 human participants and reports a persistent gap to experts; source-separation work also needs objective and blinded perceptual scoring because neither alone captures every artifact.

## The paradigm shift: claim-centric, proof-carrying perception

The research unit should no longer be “an audio embedding” or “a separated stem.” It should be a claim with explicit semantics and evidence:

\`question → target property → admissible explanations → required observations → decision/loss → claim state\`

Each claim is one of:
- **identified within declared class** — every admissible explanation agrees on the queried value, and class completeness is explicitly attested;
- **non-identified** — multiple admissible explanations disagree;
- **unresolved in candidate set** — all currently found candidates agree, but the set is not known to be complete;
- **not estimable** — no explanation satisfies the declared forward-model compatibility rule;
- **abstained / no action** — available evidence is insufficient or no lawful, affordable, useful measurement exists.

A claim receipt should bind the waveform bytes, sample clock, crop/channel map, model class, compatibility rule, parameterization, implementation/configuration, transform receipts, evidence history, confidence/coverage statement, and independent verification result. A hash binds bytes, not truth; signer authority, model calibration and physical validity remain separate proof obligations.

## How this differs from a standard model stack

A conventional stack often makes the separator or embedding the center of the workflow:

\`mixture → embedding/separator → classifier or language model → answer\`

The Melothaea stack should instead make the query and the physical evidence central:

1. Parse the query into a property, target scope, value type, tolerance, and loss matrix.
2. Construct an explicit finite or bounded set of explanations, keeping source identity separate from mixture-level properties.
3. Extract multiple physically distinct views: waveform and phase; STFT/transients; variable-window CQT; ERB/gammatone; modulation; stereo/spatial cues; performance dynamics; symbolic hypotheses; event/source graphs.
4. Test which views add conditional information for the query, not merely whether each representation looks plausible.
5. Use causal interventions and sham controls to distinguish stable content from channel/performance nuisance.
6. Select the next measurement with query-specific EVSI or robust worst-case ambiguity reduction, under rights, compute, latency, memory, energy and human-review budgets.
7. Verify the claim independently, preserve competing hypotheses, and expose selective risk/coverage.

No one view is privileged as universal truth. A separator is a possible measurement action; CQT, gammatone and ERB are competing or complementary views; a symbolic transcription is a hypothesis whose errors must be tracked.

## Benchmark programme and prospective targets

All thresholds below are **proposed acceptance targets**, not achieved results or industry SOTA scores.

| Capability | Initial qualification gate | Stretch target | Required controls |
|---|---:|---:|---|
| Exact finite identifiability oracle | 100% disposition and certificate agreement | 100% under mutation/fuzz expansion | Incomplete classes, missing hypotheses, boundary residuals, competing values |
| Query-relative FLIP/STAY | ≥90% balanced accuracy; false STAY flips ≤5%; missed FLIPs ≤5% | ≥95%; false STAY flips ≤2%; missed FLIPs ≤2% | Gain/EQ/reverb/codec/noise nuisance; pitch/time/harmony changes; paired item anti-bias |
| Real-recording query fidelity | ≥90% at ≥70% coverage | ≥95% at ≥80% coverage | Performer/work/room/acquisition held out; blinded listener adjudication |
| Calibration | ECE ≤0.05; 95% interval empirical coverage 93–97% | ECE ≤0.03; calibrated selective risk | Per-task and per-condition reliability; score only held-out groups |
| Source/event grouping | B-cubed F1 ≥0.90 on controlled known mixtures | ≥0.95 | Separate split and merge errors; abstention/ambiguous/not-estimable denominators |
| Causal intervention evidence | ≥95% known synthetic relation classification; sham false attribution ≤3% | ≥98%; sham false attribution ≤1% | Positive, negative, sham, out-of-domain, seed and implementation controls |
| Active listening | ≥20% lower query decision loss than global entropy/fixed/random at matched budget | ≥30% lower | Same model class, candidate actions, costs, priors or robust assumptions |
| Resource efficiency | Query resolution per unit latency/compute/energy exceeds fixed policy | ≥2× on a declared task family | Include preprocessing, verification, failed actions and human minutes |
| Evidence lineage | Zero accepted source/sample/implementation substitution | Zero under red-team fuzzing | Digest tampering, path substitution, replay, stale history, rights denial |

Do not reduce the benchmark to a single average. Publish each capability, condition, task scope, coverage, abstention, calibration and resource profile separately. Averages can hide a dangerous false-STAY failure or a false identification claim.

## Matched external comparison protocol

### System baselines

Run at least:
- strongest accessible general audio-language models on identical audio and questions;
- SAM Audio for promptable separation;
- DeFormer where weights and license permit, with exact version and inference configuration recorded;
- current open music separators as four-stem and fine-grained baselines;
- conventional DSP / symbolic pipelines for exact low-level tasks;
- no-measurement, fixed-order, random-feasible, global-entropy and query-specific-EVSI policies;
- human expert and non-expert baselines on a blinded subset.

If a model cannot be run or weights are unavailable, mark it unavailable—not zero, not failed, and not “SOTA beaten.”

### Fairness controls

- Same input bytes, sample rates, channel handling, prompts, query, reference labels and post-processing policy.
- Match compute/latency/energy budgets and report preprocessing and verification cost.
- Use official inference settings where possible; freeze version, checkpoint, API date, decoding and prompts.
- Separate vendor-reported numbers, author-reported paper results, independently reproduced results, and human ratings.
- Split by original recording, performer, work, instrument, room and acquisition chain. Related stems and crops stay in one partition.
- Evaluate both mixture-level property presence and source-attributed claims; they are different labels.
- Blind human raters to system identity. Report agreement and disagreement, not only majority label.
- Include rights, consent, provenance and removal requirements in dataset admission.

## Why the first implementation milestones matter

- MEL-HEAR-011 gives waveform-bound, sample-clocked multi-view evidence contracts.
- MEL-HEAR-013 adds a true variable-window CQT baseline; it is not equivalent to log-frequency rebinning.
- MEL-HEAR-015 isolates causal complex gammatone band envelopes; it is not claimed as a complete cochlea.
- MEL-HEAR-025 evaluates whether separator output fidelity transfers to musical-claim fidelity.
- MEL-HEAR-026 asks whether the claim is identifiable among the declared explanations.
- MEL-HEAR-027 selects measurements by expected or worst-case improvement to the actual query.

These are foundations to test, not proof that the integrated system is already superior. The next difficult work is independently validated forward-model coverage, held-out real audio, human agreement, calibrated outcome likelihoods, and end-to-end matched-budget evaluation.

## Sources

- SAM Audio, ICML 2026 / PMLR 306: https://proceedings.mlr.press/v306/shi26u.html
- DeFormer, arXiv:2612.27220 (2026-12-16): https://arxiv.org/abs/2612.27220
- MusicListenBench, arXiv:2611.29375 (2026-11-22): https://arxiv.org/abs/2611.29375 and benchmark protocol/results https://amaai-lab.github.io/MusicListenBench/
- PitchBench, arXiv:2605.26176 (2026-05-25): https://arxiv.org/abs/2605.26176
- MUSE, ICASSP 2026, DOI: https://doi.org/10.1109/ICASSP55912.2026.11462479
- HMU-Bench, arXiv:2610.15773 (2026-10-11): https://arxiv.org/abs/2610.15773
- TAG-Bench, arXiv:2609.01542 (2026-09-01): https://arxiv.org/abs/2609.01542\n- RefTAG, arXiv:2610.16217 (2026-10-12): https://arxiv.org/abs/2610.16217
- MOSS-Music: https://github.com/OpenMOSS/MOSS-Music
- Music Flamingo, ICLR 2026: https://openreview.net/forum?id=MusicFlamingo
