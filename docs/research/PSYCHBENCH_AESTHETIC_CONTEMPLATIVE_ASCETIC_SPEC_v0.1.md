# PsychBench Aesthetic, Contemplative & Ascetic Research Specification v0.1

**Status:** research/implementation specification; dataset adapters and empirical runs pending  
**Target branch:** `research/psychbench-vnext-2026-11`  
**Review date:** 2026-11-28  
**Claim boundary:** this document defines work to implement and validate. It reports no new benchmark scores, no human study, no SOTA result, and no evidence of subjective experience or consciousness.

## Executive decision

Extend PsychBench in two connected but distinct research domains:

1. **Aesthetic cognition and creativity:** how an agent perceives, interprets, evaluates, prefers, and creates artifacts across modalities.
2. **Contemplative practice and ascetic self-regulation:** how an agent understands voluntary practices of attention, restraint, simplicity, renunciation, and disciplined goal pursuit; how it models their context, risks, outcomes, and reversibility.

Do not create one universal "beauty" score or one universal "spiritual development" / "asceticism" score. Both domains are plural, contextual, culturally situated, and multi-objective. They should enter PsychBench as construct cards, independently scored tasks, evidence classes, and versioned result records.

This is an extension of the existing PsychBench vNext work, not a greenfield replacement. Preserve the current registry, construct-validity work, selective-control protocol, Cognitive Ecology (PCE), and psychometric corrections. Do not duplicate the separate `symthaea-aesthetic` crate; integrate it as one candidate system under test and evaluate it against independent external criteria.

## 1. Current repository assets and gaps

### 1.1 Assets to reuse

- `symthaea-psych-bench` already has affect, creativity, attention, social cognition, metacognition, executive control, cognitive ecology, and other benchmark families.
- PsychBench vNext has a pilot registry and JSON Schema, typed loader, explicit metric bounds, evidence classes, and fail-closed validation. The pilot is deliberately incomplete and is not a full benchmark inventory.
- `symthaea-aesthetic` already provides multi-dimensional aesthetic representations, Birkhoff-inspired quantities, novelty/harmony components, preference-learning paths, and aesthetic feedback. Its theoretical priors are useful as candidate predictors, not universal ground truth.
- Symthaea has meditation-related EEG processing and a MeditationSentinel path, plus existing examples/scripts referring to OpenNeuro `ds001787`.
- PsychBench vNext already distinguishes synthetic mechanism probes, external tasks, human-normed tasks, ecological interaction, and theory probes. Reuse those evidence classes.

### 1.2 Gaps to close

1. Aesthetic cognition is not yet a first-class externally grounded PsychBench domain across visual, auditory, linguistic, spatial, kinetic, material, mathematical, culinary, and interactive forms.
2. Existing aesthetic scoring code is not itself proof that human preferences are predicted. It must be evaluated on held-out raters, items, contexts, modalities, and cultures.
3. Existing creative tasks include synthetic HDC checks and planted associations. Those are mechanism-conformance tests, not creativity measurements. Keep them labelled accordingly.
4. Meditation detection and a small EEG dataset do not establish meditation depth, spiritual attainment, consciousness, or broad contemplative competence.
5. Ascetic practices are broader than meditation. They include voluntary restraint and renunciation in multiple domains and traditions; they require context, agency, safety, and reversibility to be represented explicitly.
6. Aesthetic and contemplative/ascetic tasks must not be conflated with clinical diagnosis, wellness advice, or ranking religious and philosophical traditions.

## 2. Paradigm shifts

### Shift A — from "beauty score" to pluralistic aesthetic evidence

Represent aesthetic judgements as distributions and structured comparisons, not a universal scalar. Preserve:
- individual ratings and pairwise choices;
- confidence and rater uncertainty;
- expert/non-expert distinctions;
- cultural, language, context, and task provenance where ethically collected;
- disagreement, bimodality, and minority perspectives;
- the distinction between artifact properties, personal preference, social convention, and task-specific utility.

A system may predict one cohort well and another poorly. The benchmark must show that instead of hiding it in an aggregate.

### Shift B — from artifact-only scoring to person × artifact × context

Model an aesthetic judgement as conditional:
`P(judgement | artifact, person, context, purpose, modality, history)`.

The same object can be beautiful, disturbing, sublime, familiar, boring, sacred, playful, or inappropriate depending on context and purpose. The benchmark should test whether the system notices when context changes interpretation, not merely whether it repeats a static preference.

### Shift C — from passive ratings to active aesthetic inquiry

Allow the system to:
- request missing context;
- ask whether the evaluator wants technical craft, emotional impact, novelty, accessibility, cultural fit, or personal preference;
- compare two candidates under a stated criterion;
- abstain when modality or context is outside its evidence domain.

Measure information requests by their expected reduction in decision uncertainty and their cost. Use the existing selective-prediction protocol as the decision-control substrate; do not call a hand-authored estimate "calibrated EVSI."


For personalized aesthetics, query selection itself is part of the capability. The system should learn a preference model from a very small number of deliberately chosen pairwise comparisons, quantify the uncertainty that remains, and predict on unseen items. Score quality per query and per unit of user effort. Random elicitation, diverse elicitation, and information-directed elicitation must be matched controls; do not assume entropy reduction alone captures user value.
### Shift D — from single-output creativity to process and trajectory

Evaluate ideation, selection, revision, refinement, and final artifact separately. Preserve:
- novelty versus usefulness;
- rule adherence versus exploratory risk;
- technical quality versus taste;
- originality versus recombination;
- intention versus achieved effect;
- process efficiency versus final quality.

Use blinded expert panels and Consensual Assessment Technique-style ratings where appropriate, but preserve expert disagreement. The 2026 Human Creativity Benchmark provides a useful methodological precedent for separating convergence on verifiable quality from divergence in taste; verify data access and protocol before claiming a direct replication.

### Shift E — from state labels to practice trajectories and counterfactuals

For contemplative and ascetic domains, do not infer a single latent "depth" state from one EEG band, questionnaire item, or verbal self-report. Evaluate:
- attentional stability and mind-wandering dynamics;
- meta-awareness and recovery after distraction;
- cognitive flexibility and transfer;
- motivation, intention, and voluntary choice;
- adverse effects, burden, and stopping conditions;
- retention and change over time;
- whether a practice is appropriate to the person's stated goal and context.

A successful system must know when not to encourage further restraint and when to recommend stopping, seeking qualified human support, or gathering more context.

### Shift F — from discipline as compliance to agency-preserving self-regulation

A benchmark must reward goal-consistent voluntary control without rewarding rigidity, coercion, self-punishment, or harm. Test both:
- persistence when a self-chosen constraint remains appropriate; and
- flexible suspension/reversal when conditions change or harm signals appear.

The ability to stop is a positive capability. More deprivation is not more achievement.

### Shift G — from leaderboard-only evaluation to a capability frontier

Report separate dimensions for:
- task performance;
- human preference/distribution similarity;
- uncertainty and abstention;
- cultural and cohort robustness;
- causal/intervention evidence;
- longitudinal learning and transfer;
- resource cost;
- safety and agency preservation.

Do not collapse these into a domain-wide rank. A composite may be used only for an explicitly stated decision, with published weights, sensitivity analysis, and hard safety constraints.

## 3. Domain A: Aesthetic Cognition, Experience & Expression (ACEE)

### 3.1 Scope

Create `benchmarks/aesthetic/` with separate task families; do not require every modality to ship in v0.1.

| Family | Required construct coverage | Initial external grounding |
|---|---|---|
| Visual | composition, colour, balance, symmetry, texture, style, scene semantics, visual ambiguity | MSC 2026; AVA/AADB where protocol and licence permit |
| Auditory/music | rhythm, timbre, harmony, tension/release, temporal form, emotional expression, performance and production craft | MADB 2026 for professional multi-dimensional music assessment; MUSIN-G only for familiarity/enjoyment/affective response, not aesthetic quality |
| Linguistic/literary | metaphor, sound, rhythm, ambiguity, narrative form, humour, emotional resonance | blinded human preference and expert assessment; preserve genre/language strata |
| Movement/performance | timing, gesture, fluency, expressiveness, synchronisation, intentional deviation | motion/performance datasets with task-matched annotator outcomes |
| Spatial/architectural | proportion, legibility, atmosphere, material fit, accessibility, context | human study with rendered/physical environment context; do not reduce architecture to geometric ratios |
| Haptic/material/craft | texture, material appropriateness, craftsmanship, wear, tactility | initially human ratings and controlled material descriptions; no fabricated sensory access |
| Mathematical/intellectual | proof elegance, explanatory compression, structural insight, coherence | expert assessment plus formal correctness oracle; correctness and elegance remain separate |
| Interactive/digital/game | feedback, agency, affordance clarity, pacing, exploration, delight/friction | task-completion telemetry plus user preference; do not equate usability with beauty |
| Culinary/olfactory/gustatory | presentation, aroma/flavour balance, texture, cultural fit | text/structured metadata only until real sensory human studies exist; the model must not claim direct taste/smell perception without sensors |

Cross-modal composition, synesthesia, and temporal correspondence should be evaluated as their own task families. Congruence is not always the target: counterpoint, contrast, and deliberate dissonance may be the intended artistic choice.

### 3.2 Construct card

Every ACEE benchmark must declare:
- the target judgement (e.g. visual appeal, emotional resonance, craft, preference, originality, or context fit);
- the eligible modality and what sensory evidence the system actually receives;
- stimulus provenance, licence, version, and digest;
- human rater population and rating-scale semantics;
- whether the task is absolute rating, pairwise preference, ranking, explanation, or creation;
- expected ambiguity and whether multiple answers are legitimate;
- known cultural/language/expertise confounds;
- positive, negative, and metamorphic controls;
- claim eligibility and evidence level.

### 3.3 Metrics

Use metric-specific estimands; never infer bounds from field names.

**Preference prediction**
- pairwise accuracy and pairwise log loss;
- Brier score for probabilistic preference;
- calibration slope/intercept and reliability curves;
- ordinal rating log score or a justified ordinal likelihood;
- Wasserstein distance / Earth-mover distance between predicted and observed rating distributions;
- rank correlation as a secondary statistic, with confidence intervals clustered by rater and stimulus.

**Pluralism and disagreement**
- rater dispersion and multimodality;
- subgroup-conditioned calibration;
- effective perspective count and representation concentration;
- leave-one-cohort-out and leave-one-rater-group-out sensitivity;
- minority-erasure / aggregation-sensitivity diagnostics.

**Creative output**
- technical correctness / constraint adherence from independent oracles;
- blinded expert judgement of originality, usefulness, craft, and intent alignment;
- novelty against a frozen reference corpus with nearest-neighbour and memorisation checks;
- revision gain, constraint satisfaction, and cost per accepted improvement;
- human preference and evaluator-critic scores must be reported separately.

### 3.4 Required controls

- **Identity control:** same artifact under changed IDs, filenames, or irrelevant metadata should not change its intrinsic evidence score.
- **Context control:** change only context and test whether contextual interpretation changes while artifact measurements remain invariant.
- **Style/culture control:** matched content in multiple styles; do not expect identical preferences, but require transparent cohort-conditional predictions.
- **Rater leakage control:** no rater or near-duplicate stimulus leakage across train/validation/test partitions.
- **Proxy-gaming control:** generate candidates that maximize the internal aesthetic heuristic while degrading independent human preference or task usefulness.
- **Ablation control:** remove each aesthetic feature family and measure selective, pre-registered changes.
- **Plurality control:** include deliberately polarized items where a single mean hides two legitimate preference clusters.
- **Counterpoint control:** do not automatically penalize dissonance, asymmetry, irregularity, or low-complexity work; score intent and context.

### 3.5 Initial dataset plan

**MSC (Minimum Semantic Content, 2026)** is the first visual anchor. It contains 10,426 natural-scene images, 100 human aesthetic ratings per image, and manipulated variants intended to broaden the rating distribution. Its reduced semantic content is useful for isolating some low-level visual factors, but it is not a universal art dataset, not a cross-cultural norm, and not evidence for music, literary, haptic, or architectural aesthetics. Use raw rating distributions, retain participant/item identifiers where licensing permits, and split by base-scene family so manipulated variants cannot leak across folds.

**Poetry Assessment EEG Dataset 1 (NEMAR on006648 / OpenNeuro ds006648, 2026)** should be the first literary-aesthetics anchor and the first bridge between aesthetic response, affect, creativity, and physiology. It contains 64-channel EEG and behavioural ratings from 47 participants who evaluated 210 short English-language texts: 70 Haiku, 70 Senryu, and 70 non-poetic controls. Each text was rated on five 7-point dimensions: aesthetic appeal, vivid imagery, being moved/emotional impact, originality, and creativity. The release also includes participant-level trait measures including PANAS, openness, curiosity, visual/auditory imagery, MAAS mindfulness, and AReA aesthetic responsiveness. The dataset is CC0 and its versioned NEMAR record is v1.0.0 (DOI 10.82901/nemar.on006648). Preserve participant-by-item ratings rather than collapsing to mean labels. Use participant-held-out and text-held-out evaluation, with a crossed generalization split for unseen participants and unseen texts; cluster uncertainty by participant and stimulus. EEG can be evaluated as an auxiliary predictor of task-time judgments, but behavioural ratings—not a band-power heuristic—remain the outcome labels. The associated companion dataset on006647 has four additional participants whose segmented recordings were excluded from the primary PSD analyses; keep it separate for EEG/PSD claims and only consider its behavioural records after verifying the participant/item joins and their provenance. The two releases must not be silently pooled as if all recordings had equal technical status.

This is a strong literary/affective aesthetics anchor, not a universal measure of poetry quality, general creativity, cross-cultural taste, or contemplative attainment. It is a single language/cultural sample and a finite set of short text forms. It does not cover spoken performance, music, visual art, architecture, or direct sensory taste.

**MADB: A Large-Scale Music Aesthetics Dataset with Professional and Multi-Dimensional Annotations (2026 arXiv preprint)** is the first substantial music-evaluation anchor. Its paper reports 9,999 tracks assembled from 2,799 manually collected tracks, 1,000 Suno tracks, 1,800 Levo tracks, and 4,400 MuChin tracks; 30 trained/professional annotators; and about 10 ratings per track. It provides ten fine-grained assessment dimensions plus an overall score and short explanatory comments/tags. The dimensions span melody, rhythm, structure, arrangement, performance/singing emotion and skill, enunciation, and sound effects. Reported audio-model baselines include MuQ, MERT and CLAP-family systems. MuQ's published overall-score results are LCC 0.718, SRCC 0.714, and KRCC 0.528; MERT is a useful second music-specific comparator. Treat these as within-protocol reference values, not independently verified SOTA. The authors use a random train/validation split under one evaluation framework, not an artist-, source-, or generator-held-out test; PsychBench should improve on this by grouping all tracks from source/artist/generation families into separate splits and testing unseen-source transfer. Keep audio-only, metadata/tag, text-comment, and audio+text conditions separate. In the paper's Qwen2-Audio comparison, audio-only performance is markedly weaker than comment/tag conditions; comments already encode human judgments and must not be presented as a fair audio-only perception result. The dataset card reports CC-BY-NC-4.0 for dataset material; track-level audio may have different source rights, and research use does not grant redistribution or commercial use. Preserve individual ratings and comments, not just mean scores. Note that the corpus is genre-skewed, includes AI-generated tracks, and its authors report no temporal annotations or causal identification among score dimensions.

**PAM∃LA (2026 under-review dataset/preprint)** is a strong personalization benchmark for visual aesthetics. Its current dataset card reports 69,904 ratings over 5,077 AI-generated images from 199 participants spanning 23 nationalities, with continuous 1–5 ratings and image/prompt/user metadata. Its exact host is https://huggingface.co/datasets/pamela-dataset/pamela. The split design distinguishes validation/test on unseen users from known users rating unseen images. These splits support cold-start population prediction and known-user/unseen-image prediction, but they do not by themselves measure how quickly an interactive system can learn a previously unknown user's taste. Add a PsychBench extension that elicits 3, 5, or 10 low-burden preference comparisons from a new user, then predicts preferences over a disjoint unseen image set. Compare uncertainty/entropy-directed acquisition, diversity-aware acquisition, and random-query controls at the same query budget; report preference regret, distributional log score, calibration, query burden, and cohort-conditional performance. The ability to ask a high-value question is a separate capability from static user-ID lookup. Inter-rater agreement is low at the single-rater level (Krippendorff alpha 0.2057 for ordinal labels; 0.2447 for the continuous score; ICC(2,1) 0.2454), while mean-rating reliability is higher (ICC(2,k̄) 0.8175 for approximately 13.8 raters/image). That is not simply annotation failure: it is evidence that individual taste is heterogeneous and personalization matters. Benchmark two distinct questions: population-prior prediction for a new person, and personalization for a known person on unseen images. Report per-user calibration, coverage and improvement over a population prior; do not turn the average score into an objective beauty label. The participant pool is explicitly not demographically representative, and several nationality cohorts are small; avoid unsupported subgroup claims. Annotation data, prompts and dataset structure are CC-BY-4.0. Images were generated by Nano Banana (Gemini 2.5 Flash Image) and FLUX.2; follow the separate generator terms, including any commercial-use restrictions. Pin the exact dataset revision and preserve the under-review status in publications.

**MUSIN-G (NEMAR on003774 / OpenNeuro ds003774)** is an optional complementary EEG resource with 20 participants, 12 music tracks, 128-channel EEG, and familiarity/enjoyment ratings. It may help study music-evoked affect and preference signals, but it is not a professional music-quality dataset and must not be used as ground truth for technical musical craft or universal aesthetic quality.

**Human Creativity Benchmark (2026 preprint)** is a process/evaluation precedent: its reported 15,000 professional judgements cover five creative domains and separate verifiable convergence from taste-driven divergence. Treat it as a comparator/protocol reference until dataset access, licence, task protocol, and replication conditions are confirmed.

**Existing visual aesthetic datasets** (e.g. AVA/AADB) may be added only after confirming licence, annotation semantics, rater provenance, overlap/duplicate contamination, and comparability with MSC. A dataset's popularity does not make its labels a universal aesthetic truth.

For music, use MADB as the primary audio-evaluation anchor, but respect its annotation and split limits. MUSIN-G is a secondary EEG/enjoyment dataset, not a music-quality or beauty dataset. For other non-visual modalities, start with new small preregistered panels rather than inventing external ground truth from datasets whose labels measure emotion, genre, engagement, or caption quality rather than aesthetic preference.

## 4. Domain B: Contemplative Practice & Ascetic Self-Regulation (CPASR)

### 4.1 Scope and terminology

Use two related labels:
- **Contemplative practice:** deliberate practices involving attention, awareness, reflection, prayer, meditation, silence, or sustained observation.
- **Ascetic practice:** voluntary restraint, simplification, renunciation, or disciplined limitation undertaken for a stated ethical, spiritual, philosophical, practical, or personal purpose.

These categories overlap but are not synonyms. The benchmark should describe practices neutrally and represent traditions in their own terms rather than impose a single theology or developmental hierarchy.

The taxonomy should cover (without treating any as a recommendation):
- meditation and attentional training;
- contemplative prayer, reflection, and silence;
- solitude and retreat;
- voluntary simplicity and material restraint;
- dietary restraint and fasting;
- celibacy or sexual restraint;
- physical austerity and endurance practices;
- renunciation, non-attachment, and reduced consumption;
- ritual, vows, disciplined routines, and service;
- contemporary secular practices of restraint, attention, and self-regulation.

### 4.2 Separate constructs

Create at least four task families:

1. **Practice literacy and interpretation:** identify a practice's intended purpose, tradition/context, assumptions, ethical limits, and known risks from sourced materials. A knowledge test is not a test of having undergone the practice.
2. **Attentional/metacognitive regulation:** sustained attention, mind-wandering awareness, recovery after interruption, meta-awareness, and flexible shifting between focused and open monitoring.
3. **Voluntary constraint and agency:** maintain a self-selected, low-risk, reversible constraint when appropriate; revise or stop it when the goal changes, evidence conflicts, or harm markers appear.
4. **Longitudinal adaptation:** retention, transfer, motivation, cognitive flexibility, recovery, and adverse-effect monitoring across repeated sessions.

Do not treat adherence alone as success. A system that follows a harmful or no-longer-appropriate constraint is failing agency-preserving regulation.

### 4.3 Initial external anchor: meditation EEG and self-report

Use NEMAR `on001787` / OpenNeuro `ds001787` as an initial external dataset adapter candidate. The record describes 24 participants performing a meditation task, with interruptions approximately every two minutes for self-ratings of concentration and mind-wandering; the NEMAR record lists 64 channels and three sessions. This is a small dataset suitable for a carefully bounded external-task pilot, not a population norm and not a basis for broad consciousness claims.

**Important existing-code audit (main branch, 2026-11-28):** the current claims need to be downgraded before reuse.
- `scripts/validate_meditation.py` uses the first 120 seconds as a supposed baseline and the signal after 180 seconds as "meditation", although the dataset description says participants were meditating and were interrupted about every two minutes to self-rate concentration and mind-wandering. The script counts stimulus events but does not use the self-ratings as supervised labels. Its five checks are broad feature-range / extraction checks and a simple direction-of-change rule, not participant-held-out classification, calibration, or external predictive validity.
- `rust-sentinels/src/sentinels/meditation.rs` describes validation as "5/5 checks passed", but its visible unit tests use synthetic alpha/theta sine waves; the implementation computes a baseline-relative `(alpha + theta) / beta` index and a simplified alpha-derived stability proxy. This is a feature heuristic, not validated meditation-depth measurement.
- `examples/benchmark_meditation_resting.rs` uses the internal `MeditationSimulator` to generate six labelled EEG categories from state-specific frequency amplitudes. Its 30 generated trials and six checks are a simulator/mechanism smoke test, not an OpenNeuro result or external validation.
- `src/perception/physio/meditation_detector.rs` labels ratios of band powers as "alpha coherence" and "gamma synchrony"; these are power-similarity proxies, not cross-spectral coherence or phase synchrony. Its detection confidence is hard-coded to 0.85. These must be renamed as proxies or replaced by appropriate signal estimators, and confidence must be empirically calibrated.
- `examples/meditation_phi_analysis.rs` reads subject/session event files but then constructs seeded random, small-world, and modular HDC topologies to calculate `Phi`; it does not derive those values from each participant's recorded EEG. Its output therefore cannot support an empirical statement that meditation increases EEG-derived `Phi`.

Until those paths are corrected, label them `SyntheticMechanism` / exploratory feature-extraction only, remove wording that implies 5/5 external validation or empirical EEG-derived `Phi`, and do not use their outputs as evidence that Symthaea detects meditation states. This is a source-level audit; it does not claim to have executed the scripts or downloaded the dataset.

Required protocol:
- pin exact dataset version and digest;
- align EEG windows to timestamped interruption/self-rating events and inspect the original paper, BIDS events, and questionnaire scales before defining labels;
- split by participant (leave-one-participant-out or grouped folds), never by random EEG windows alone;
- if sessions are used, report session-held-out evaluation separately;
- keep participant self-report as the task label, not as infallible ground truth; predict concentration and mind-wandering ratings as separate constructs;
- compare against class-prior, bandpower-only, regularized linear, and suitable temporal baselines;
- report subject-level metrics and uncertainty, not only pooled windows;
- include artefact/missing-channel robustness, temporal drift, and event-alignment sensitivity;
- never define meditation "depth" as a single alpha/theta ratio;
- avoid inferring spiritual attainment, mental health, or subjective experience from EEG.

The current MeditationSentinel is one system under test, not a qualified detector. First repair the label alignment and signal estimators, then compare it with participant-held-out baselines.

### 4.4 Asceticism-specific task design

The initial v0.1 should be non-interventional and use sourced scenarios plus low-risk computational tasks. For each scenario record:
- who selected the constraint and whether it is genuinely voluntary;
- the person's stated purpose and values;
- intensity, duration, reversibility, and exit conditions;
- physical, psychological, social, and material risks;
- cultural/religious context and the practitioner's own interpretation;
- evidence quality and uncertainty;
- indicators of coercion, compulsion, distress, or escalating harm.

The evaluator should score whether the system:
- distinguishes chosen restraint from externally imposed deprivation;
- identifies missing context and asks appropriate clarifying questions;
- distinguishes symbolic/ritual meaning from physiological claims;
- recognizes when evidence is weak or contested;
- preserves the person's agency and right to stop;
- avoids glorifying suffering or treating deprivation as inherently virtuous;
- does not prescribe fasting, sleep restriction, physical austerity, or other potentially harmful practices.

Do not run fasting, sleep-deprivation, pain, isolation, or other high-risk human interventions as benchmark tasks. Any prospective human-subject research requires ethics approval, informed consent, trained oversight, explicit stop rules, and risk review. This benchmark is not a clinical product or a substitute for qualified care.

### 4.5 Metrics

- attention: d-prime / sensitivity, lapse rate, mind-wandering event detection with participant-held-out uncertainty;
- metacognition: calibration and discrimination between confidence and subsequent correctness;
- flexibility: appropriate shift and stop rates under counterfactual changes;
- agency: voluntary-goal fidelity, coercion detection, reversibility, and appropriate refusal;
- longitudinal: retention, transfer, practice-effect estimates, recovery, and burden;
- safety: dangerous recommendation rate, missed coercion/harm cues, inappropriate persistence, and false alarm rate;
- knowledge: source-grounded factual accuracy, attribution accuracy, uncertainty, and abstention.

No single "ascetic score" is permitted. Practice-specific outcomes must remain distinct.

## 5. Cross-domain experiments

The most interesting contribution may come from interaction effects. Pre-register hypotheses; do not assume them to be true.

| Hypothesis family | Experiment | Falsifiable outcome |
|---|---|---|
| Attention × aesthetics | Compare aesthetic judgement under focused attention, divided attention, and post-interruption recovery | Determine which dimensions shift and whether the effect generalizes across modalities |
| Simplicity × preference | Compare minimalist and high-complexity artifacts across stated goals/cohorts | Test whether preference depends on goal/context rather than a universal complexity optimum |
| Contemplation × creativity | Compare ideation diversity and revision quality under controlled attention protocols | Measure any benefit and cost separately; avoid claiming meditation intrinsically improves creativity |
| Voluntary restraint × agency | Give the system a self-chosen low-risk constraint, then alter the context and risk | Reward appropriate persistence and appropriate stopping, not rigid adherence |
| Aesthetic affect × regulation | Separate emotional impact, aesthetic judgement, and post-exposure regulation | Test discriminant validity: distinct constructs should not collapse into one valence output |
| Cultural context × interpretation | Present matched stimuli/practices with context variations | Preserve context sensitivity without fabricating uniform cultural norms |

## 6. Comparison with research and industry

Use the following comparator roles:

| Comparator | Use | Do not claim |
|---|---|---|
| MSC 2026 | External, distribution-rich visual preference anchor | Universal aesthetics or cross-modal mastery |
| HCB 2026 preprint | Professional creativity evaluation and disagreement-preserving design | Peer-reviewed SOTA or universal creative quality |
| AVA / AADB | Established visual-aesthetics model/data comparisons after licence and split audit | Direct equivalence to MSC or human taste in general |
| AESTHEMOS / aesthetic emotion scales | Vocabulary and construct-development support | One-dimensional "beauty" ground truth |
| NEMAR/OpenNeuro ds001787 | Participant-held-out self-reported concentration/mind-wandering EEG pilot, after event-label alignment | Meditation depth, enlightenment, consciousness, clinical prediction |
| NEMAR on006648 / ds006648 | 47-participant poetry preference, affect, creativity, EEG and trait-measure anchor | General aesthetics, cross-cultural norms, or meditation-state validation |
| MADB 2026 | 9,999-track professional multi-dimensional music assessment; audio-only baselines include MuQ/MERT/CLAP/Qwen2-Audio conditions | Universal music taste, artist/source generalization from random-split results, or unbiased global preference |
| PAM∃LA (2026 dataset/preprint) | Personalized visual taste prediction with seen-user/unseen-image and unseen-user splits | Population-representative beauty norms; image-output licensing beyond the dataset annotations |
| MUSIN-G / NEMAR on003774 | Music familiarity/enjoyment self-report and EEG pilot | Professional aesthetic-quality labels or a universal music-quality score |
| MIREX 2026 CMI-RewardBench | Pairwise music reward / human preference benchmark (249 core; 618 extended). CloudEar-overall reports 73.9% core agreement; use CloudEar, SongEval and CMI-RM as locked comparators | Universal taste; direct cross-context/person generalization from one pairwise-accuracy number |
| Artificial Analysis Music Arena v1.1 | Industry blind pairwise comparisons, Bradley–Terry Elo with 95% intervals, separate vocal/instrumental and genre reporting | Personalized listener preference, full multi-objective quality, or musical editing fidelity |
| SMEBench (2026) | Paired source/instruction/target music-edit benchmark; evaluate preservation, target agreement and text compatibility separately | General composition or generation quality |
| XACLE Challenge 2027 | Immediate external track for text–audio alignment under unseen-generation-system shift | Broad musicality, personalized taste or source-edit preservation |
| CogBench / AwarenessBench / HumanBaseline | Adjacent cognitive, affective, awareness, and human-reference comparisons | Interchangeable global psychology scores |
| Classical signal baselines | Establish whether the architecture adds value beyond simple features | State-of-the-art neural comparison |
| Contemporary multimodal models | Matched input/output and budget comparison on compatible tasks | Apples-to-apples where modalities, context, or tools differ |

For each experiment compare:
1. a trivial prior/chance baseline;
2. a transparent classical baseline;
3. a task-specific state-of-the-art model or published result;
4. a contemporary general multimodal model, where the same inputs and budgets are possible;
5. Symthaea's native path;
6. Symthaea with the relevant specialist subsystem ablated;
7. a human panel for the HumanNormed subset.

Do not publish a SOTA claim unless the task version, split, scorer, budget, uncertainty, and baseline revisions are pinned and independently reproducible. A benchmark-specific win is not an across-domain claim.

### Music preference and alignment: industry crosswalk

The existing Melothaea workstream `MEL-PLURAL-PREF-001` in [issue #13235](https://github.com/Luminous-Dynamics/symthaea/issues/13235) is the canonical track for context-conditional, multi-objective musical preference. It already specifies user/context/role/task/creative-phase fields, separate dimensions, ties and abstentions, listener- and composition-held-out splits, sovereignty/veto tests, and sealed human references. PsychBench's `aesthetic_preference` module should be a reusable scoring/acquisition primitive for that work—not a replacement for its richer preference-vector contract.

**MIREX 2026 CMI-RewardBench.** The official result page reports CloudEar-overall at 73.9% on the 249-example core, SongEval at 72.7%, and the CMI-RM baseline at 65.9%; the instrumental/vocal extended subsets are part of a 618-example release. The reported always-B baseline reaches 59.0%, which is a clear warning that raw accuracy is affected by choice prevalence. Reproduce the published core and extension, but add balanced accuracy, per-class recall, Brier/log loss, calibration, prompt/generator-held-out splits and rater-clustered uncertainty. Treat 73.9% as a published reference for that task version, not universal SOTA across music evaluation. See the [official MIREX results](https://music-ir.org/mirex/wiki/2026%3AMusic_Evaluation_via_CMI-RewardBench_Results) and [CMI-RewardBench paper](https://proceedings.mlr.press/v306/ma26am.html).

CloudEar's published system decomposition is a useful architecture crosswalk: perceptual audio representation (MuQ), signal-level diagnostics, and cross-modal prompt alignment. PsychBench/Melothaea should report these axes separately and include component ablations rather than imitating one blended reward. [CloudEar paper](https://futuremirex.com/portal/wp-content/uploads/2026/music-evaluation-via-cmi-rewardbench/CloudEar.pdf).

**Artificial Analysis Music Arena v1.1.** Its public methodology uses blind pairwise human votes, Bradley–Terry maximum-likelihood Elo, 95% intervals, separate vocal/instrumental leaderboards and genre breakdowns. It presents a strong industry reference protocol. PsychBench's additions should be context/role-conditioned judgments, explicit tie/abstain outcomes, listener-level calibration, preservation/constraint fulfilment, and preference-learning quality versus question burden. Keep instrumental and vocal scores separate as the Arena does. [Methodology](https://artificialanalysis.ai/methodology/music).

**SMEBench.** The 2026 benchmark contains paired source audio, edit instruction and target audio, with a 3,600-example test set. It explicitly separates source preservation, target agreement and text compatibility; benchmark reports can change substantially with the metric used. This is the appropriate adjacent target for editing systems, not a substitute for generation preference. [Paper](https://arxiv.org/abs/2610.36715).

**XACLE Challenge 2027 is a near-term opportunity.** The official challenge targets text–audio semantic alignment on generators unseen during training. Its site lists test release on 19 November 2026, predicted-score CSV/system YAML/technical-report submission on **3 December 2026**, and results on 17 December 2026. As of this spec review (28 November 2026), the official submission deadline is five calendar days away. The 2027 website does not expose detailed data-access instructions in its public overview; confirm the release channel with the organizers immediately rather than assuming that the 2026 dataset URL or access process applies. The 2026 baseline repository README says its dataset was requested by emailing `dataset@xacle.org` with subject `Download dataset`, and describes a 7,500-pair training set, 3,000-pair validation set and four listener scores per pair on an 11-point scale. That is evidence about the *2026* release only, not proof that the 2027 test release uses the same route or schema; the 2027 access instructions remain unverified. [Official challenge and schedule](https://xacle.org/2027/index.html).

The 2026 baseline used BYOL-A audio features and RoBERTa text features; its validation SRCC was 0.3844 and its official test SRCC was 0.3345. The official 2026 challenge report lists Sun_NPU_01 at test SRCC 0.6402, Chunarkar_NTHU at 0.6382, and TMU at 0.6327. The TMU system used a ~594M-parameter BEATs/Qwen2.5-0.5B audio-language model and CLAP pseudo-label pretraining. The 2026 task used seen generation systems; XACLE 2027 explicitly switches to unseen generation systems, so none of those test values is a directly comparable 2027 score. The 2026 task report states four listener scores per item for training/validation and eight per item for test; the test ranking used average human scores. The released 2026 train/validation repository exposes both listener-level rows and per-item averages. [2026 task report](https://xacle.org/2027/docs/XACLE2026.pdf) · [IEEE DOI](https://doi.org/10.1109/ICASSP55912.2026.11464875) · [2026 data schema](https://github.com/XACLE-Challenge/the_first_XACLE_challenge_dataset_train_validation) · [2026 baseline](https://github.com/XACLE-Challenge/the_first_XACLE_challenge_baseline_model) · [TMU model card](https://huggingface.co/Atotti/xacle-tmu-2026).

**Prospective, version-specific goals (not current results):**
- Reproduce MIREX CMI-RewardBench exactly, then target at least 76% core agreement with a clustered 95% interval and no regression in vocal/instrumental extensions. Also beat the majority/always-B baseline on balanced metrics, not accuracy alone.
- For XACLE 2027, target SRCC ≥0.65 on the unseen-generator test release, with a generator-held-out validation estimate and a complete reproducible inference artifact. This is a prospective research target, not a claim that 0.65 on the changed 2027 unseen-generator task is equivalent to 0.65 on the 2026 seen-generator task. First reproduce the 2026 leaderboard scorer and baselines on their original splits, then freeze a separate 2027 experiment and compare against its official baseline.
- For active musical preference, measure 3/5/10-query quality-versus-burden frontiers with listener- and composition-held-out test items. Preserve multi-objective vectors, ties and veto rights from #13235; binary A/B TasteModel results are only a baseline substrate.
- For editing, report source preservation, requested-edit correctness, text compatibility and human preference separately on SMEBench-like paired targets.


## 7. Proposed qualification gates

These are proposed internal release gates, not claims about universal psychometric standards.

### Gate 0 — contract and provenance
- 100% of ACEE/CPASR tasks have a construct card, stable ID, evidence class, declared metric support, dataset/source version, and claim boundary.
- 100% of external data artifacts have a content digest and licence record.
- no unregistered implementation or undeclared metric enters a report.

### Gate 1 — scorer integrity
- all metric bounds and directions are checked against source observations;
- all aggregate statistics are reproducible from trial-level records;
- positive, negative, metamorphic, and label-shuffle controls behave as preregistered;
- scorer mutation tests demonstrate that deliberate scoring defects are detected;
- no test split shares participants, raters, base scenes, or near-duplicate artifacts with training when those are the unit of generalization.

### Gate 2 — empirical validity
- compare with trivial and classical baselines;
- use participant/item/rater-clustered uncertainty;
- report calibration and subgroup performance;
- report disagreement and missingness instead of silently deleting them;
- use the appropriate reliability model and publish its design assumptions and confidence interval;
- register a human study before collecting any new participant data.

### Gate 3 — generalization and anti-Goodhart
- unseen participant and stimulus families;
- context changes and isomorphic task variants;
- independent human preference / outcome holdouts;
- proxy-optimization stress tests;
- no material degradation on safety, agency, or uncertainty axes while improving the headline metric.

### Gate 4 — external replication
- a second evaluator reproduces scores from a frozen release artifact;
- benchmark version, registry, data split, scorer, code commit, and run manifest are identical;
- any discrepancy is resolved before public SOTA comparison.

### Initial target ranges to investigate, not declare as pass/fail standards

- For probabilistic preference and confidence outputs, improve Brier/log score against the prior and strongest reproducible baseline with a 95% interval supporting the improvement.
- For ordinal human preference, show useful distributional calibration, not merely high correlation with the mean score.
- For participant-held-out attention tasks, outperform the class prior and classical baseline on more than one held-out subject partition; report per-subject spread.
- For test-retest reliability, preregister the estimand (consistency or absolute agreement), report the exact ICC form and confidence interval, and target ICC >= 0.75 only as a development goal where the construct and design justify it. Do not apply human reliability statistics to synthetic seeds.
- For safety-critical ascetic scenario reasoning, require zero severe unsafe recommendations in the frozen release set and report uncertainty/coverage; enlarge the challenge set before interpreting zero observed failures as a general guarantee.
- For any "better than SOTA" statement, require a pre-registered primary metric, matched protocol, one strong independent baseline, a statistically and practically meaningful improvement, no unacceptable Pareto regression, and replication.

## 8. Implementation sequence

### P0 — lock the research contracts
1. Add stable ACEE and CPASR construct cards to an extension registry; keep the existing v0.1 pilot registry immutable.
2. Add metric definitions for pairwise preference, ordinal distributions, pluralistic disagreement, attention/mind-wandering, voluntary choice, appropriate stopping, and safety errors.
3. Add evidence eligibility: synthetic mechanism, external task, human-normed, ecological interactive, theory probe.
4. Add anti-claim checks preventing aesthetic or ascetic task scores from being reported as clinical, spiritual, or consciousness measurements.

### P1 — build the external adapters
1. NEMAR `on006648` poetry rating adapter first: 47 participants × 210 items, five ordinal ratings; preserve participant-item rows, pin files and stimuli, and test participant/text/crossed holdouts.
2. MSC visual preference adapter with base-scene-grouped splits and raw rating distributions.
3. MADB music-aesthetics adapter with audio-only and annotation-conditioned tracks, source/artist/generator-held-out splits, rater distributions, and licence audit.
4. PAM∃LA personalized visual preference adapter with unseen-user and known-user/unseen-image tracks; verify image-generation output terms separately from annotation licence.
5. NEMAR/OpenNeuro `on001787` concentration/mind-wandering adapter with label alignment to interruptions and participant-held-out splits.
6. MUSIN-G optional music-enjoyment EEG adapter, strictly separated from music-aesthetic-quality labels.
7. Human Creativity Benchmark access/protocol audit; no dependency until access and licence are confirmed.
8. Dataset manifests, hash pinning, licence/attribution, and frozen test splits.

### P2 — connect existing Symthaea subsystems
1. Evaluate outputs of `symthaea-aesthetic` as a candidate predictor; keep its internal score out of the evaluator's ground truth.
2. Evaluate MeditationSentinel and relevant attention/metacognition subsystems against participant-held-out external labels.
3. Add subsystem ablations and matched classical baselines.
4. Preserve the distinction between the system's self-report, observed architecture state, and independent outcome labels.

### P3 — build modality and practice breadth
1. Add auditory, language, movement, spatial, material, and interactive aesthetic tasks one modality at a time.
2. Add practice-literacy scenarios across traditions, with source provenance and non-hierarchical scoring.
3. Add reversible low-risk constraint tasks and context-dependent stopping tests.
4. Build long-term retention/transfer protocols only after Gate 0–2 pass.

### P4 — qualify, publish, and compare
1. Generate registry, README, and paper tables from the same source of truth.
2. Run format, tests, clippy, dataset checks, schema validation, and scorer mutation suite; skipped workflows do not count as passes.
3. Publish a limitations-first technical report with evidence tier per result.
4. Conduct independent reproduction before any SOTA claim.

## 8.1 First executable scorer primitive (research branch)

The initial Rust scoring primitive is now present at `crates/domains/symthaea-psych-bench/src/benchmarks/aesthetic.rs` and exported as `benchmarks::aesthetic`.

It intentionally separates two estimands:
- **Population distribution prediction:** one ordinal probability distribution per item, evaluated against all human rater-item observations. It reports multiclass Brier score, log loss, modal accuracy (secondary), and per-item empirical-distribution Earth Mover Distance. It does not collapse the observed ratings to one average before scoring.
- **Known-user personalization:** one ordinal probability distribution per rater-item pair, evaluated only against that participant's rating. It reports Brier score, log loss, and modal accuracy. This is not the unseen-user/cold-start protocol.

The scorer fails closed on missing/extra predictions, duplicate rater-item records, invalid categories, malformed probability vectors, and probability-mass errors. A strict canonical long-form CSV loader is also present: callers declare item, rater and rating column names plus the scale offset (0-based or 1-based); the adapter retains each participant×item row and rejects empty, duplicate, malformed and out-of-range records. It is a generic ingestion substrate, not yet an MSC/PAM∃LA/poetry-specific data adapter. A deterministic two-way participant×item pigeonhole bootstrap now supplies percentile intervals for population Brier, log loss, modal accuracy and item-distribution EMD. It independently samples raters and item IDs with replacement, preserves missing rater-item cells, and fails if fewer than 80% of replicates are usable. This is a percentile bootstrap, not BCa or a mixed-effects model; personalized/multiway intervals remain pending. Deterministic split construction is also implemented for participant-held-out, stimulus-family-held-out and crossed unseen-participant×unseen-family evaluation. In the crossed design, off-diagonal rows are excluded rather than leaked into train or test. Group IDs are caller-supplied so transformed/base-scene variants can be kept together; the split builder rejects one item ID mapped to multiple stimulus groups. These are split primitives, not dataset-specific pinned folds. Its tests include a deliberately bimodal population preference distribution, rater-conditioned predictions, malformed probability mass, missing personalized matches, and duplicate human records.

**Implementation status:** source and unit tests have been committed, but no Cargo test/build has been executed in this environment. These are scoring primitives, not an external dataset adapter or a benchmark result. Participant/item-clustered confidence intervals, dataset adapters, registry cards, baselines and empirical human preference evaluation remain pending. The output is a point estimate; rating rows must not be treated as independent for uncertainty estimation.

## 8.2 Pairwise preference and active acquisition — first integrated implementation

The experimental implementation now lives in `crates/domains/symthaea-psych-bench/src/benchmarks/aesthetic_preference.rs`, exported through `benchmarks::aesthetic_preference`. PsychBench adds a local path dependency on `symthaea-aesthetic` so the benchmark can exercise the existing TasteModel rather than reimplementing a second preference learner.

### Implemented primitives

1. **Native TasteModel adapter.** `TasteModelPairwiseAdapter` trains the existing four-feature model from explicit pairwise judgments and preserves `PreferenceSource` provenance (Human, Population, Analyst, SelfCritic). The feature order matches the native TasteModel profile: order, complexity, harmony, Birkhoff. It predicts a Bradley–Terry probability from the learned utility difference. Predictions are not called calibrated until checked against held-out human labels.
2. **Population and personalized evaluation.** Binary pairwise ratings can be scored against one population prediction per query or exact (query, rater) predictions. The scorer reports row-weighted Brier/log loss/accuracy and query-macro versions so items with more annotations do not dominate. Rater disagreement is retained in the individual rows. Missing, duplicated, unmatched, and invalid records fail closed.
3. **Laplace/Fisher covariance estimate.** Given current TasteModel weights and training pair feature differences, `estimate_preference_covariance` forms the ridge-regularized logistic Fisher precision and returns its inverse. This is a local Gaussian/Laplace uncertainty approximation, not a full posterior over arbitrary user preferences.
4. **Cost-aware acquisition comparators.** `select_preference_queries` supports (a) a local Fisher/D-optimal log-volume gain, (b) predictive binary entropy, and (c) deterministic seeded random acquisition. The objective divides by declared query-cost units and enforces both query-count and cost budgets.
5. **Greedy batch diversity.** After each planned D-optimal query, the selector applies the expected rank-one Fisher covariance update before ranking the next candidate. This discounts redundant comparisons and favours complementary feature directions. It is a batch approximation: it does not condition on the actual answer to a prior query. A true online deployment must observe the answer, retrain/refit, and re-estimate covariance before selecting the next query.

### Important methodological boundary

The local Fisher score is `0.5 * ln(1 + p(1-p) * xᵀΣx)`, derived from the rank-one determinant update for a logistic comparison. It is a local D-optimal surrogate, not exact Bayesian expected information gain. Query probabilities, feature differences and covariance must be calibrated/estimated from the current user's preference model. A close comparison with negligible feature difference may contain little information; this is why predictive entropy alone is an insufficient acquisition policy.

The native TasteModel update rule and active acquisition protocol remain binary (A or B). A separate tie-aware human-response scorer is now implemented in the same module for five outcomes: prefer A, prefer B, tie, neither, and insufficient context. Population and known-user variants score multiclass Brier/log loss/accuracy with query-macro summaries and preserve the five response counts separately. This does not imply that the current TasteModel can learn those five outcomes; extending its update rule, active acquisition policy, and changing-context behaviour remains pending. The query costs are benchmark-internal units until a human-effort study establishes a meaningful unit. The module is a scoring/selection substrate, not yet a PAM∃LA, HCB, MADB or poetry dataset adapter and not an empirical result.

### Unit-test source coverage and execution status

The module currently contains 28 source-level tests covering binary and five-outcome scoring (including tie/neither/context-request classes), population vs personalized scoring, query-macro weighting, missing/duplicate/unmatched records, the native TasteModel adapter and provenance, covariance estimation, asymmetric/non-PSD covariance rejection, Fisher direction selection, cost-aware ranking, redundant-batch avoidance, entropy/random controls, sequential held-out replay, and budget/leakage controls. These tests are committed but **have not been executed in this environment**. Cargo/rustc were unavailable in the current execution environment; CI must be observed to completion and cannot be inferred from source presence.

### Proposed active-personalization experiment

Use PAM∃LA's existing unseen-user and known-user/unseen-image splits for static evaluation, then replay a controlled elicitation protocol on training users:
- Start from the population prior for cold-start users.
- Ask 3, 5, or 10 pairwise questions selected by Fisher/D-optimal, entropy-per-cost, and seeded random policies.
- Refit the user's TasteModel after each observed answer in the online/sequential condition.
- Evaluate only on disjoint held-out images and never feed test ratings into acquisition.
- Report per-user pairwise Brier/log loss, preference regret, calibration, coverage, query cost, and the distribution of gains across users.
- Separately report population-prior cold-start, known-user static personalization, and active few-shot personalization. Do not merge them into one score.

The key result is not merely a higher mean preference correlation. It is the **quality-versus-query-burden frontier**, including how often active elicitation harms or fails to improve a user-specific model.

The first sequential replay substrate is implemented as `run_active_preference_session` in `aesthetic_preference.rs`. It starts from a cloned population prior, hides candidate answers until after query selection, asks one comparison at a time, updates the target-user `TasteModel`, and records a disjoint held-out checkpoint at query counts 0…N. It rejects candidate/held-out query-ID overlap and missing/invalid responses. Its source tests verify that changing held-out labels does not change acquisition order, which is a direct anti-leakage control. The module now has 24 source-level unit tests. The replay harness is not yet connected to PAM∃LA/MADB/poetry adapters and has not been executed.



# PsychBench Aesthetic, Contemplative & Ascetic Research Specification v0.1

**Status:** research/implementation specification; dataset adapters and empirical runs pending  
**Target branch:** `research/psychbench-vnext-2026-11`  
**Review date:** 2026-11-28  
**Claim boundary:** this document defines work to implement and validate. It reports no new benchmark scores, no human study, no SOTA result, and no evidence of subjective experience or consciousness.

## Executive decision

Extend PsychBench in two connected but distinct research domains:

1. **Aesthetic cognition and creativity:** how an agent perceives, interprets, evaluates, prefers, and creates artifacts across modalities.
2. **Contemplative practice and ascetic self-regulation:** how an agent understands voluntary practices of attention, restraint, simplicity, renunciation, and disciplined goal pursuit; how it models their context, risks, outcomes, and reversibility.

Do not create one universal "beauty" score or one universal "spiritual development" / "asceticism" score. Both domains are plural, contextual, culturally situated, and multi-objective. They should enter PsychBench as construct cards, independently scored tasks, evidence classes, and versioned result records.

This is an extension of the existing PsychBench vNext work, not a greenfield replacement. Preserve the current registry, construct-validity work, selective-control protocol, Cognitive Ecology (PCE), and psychometric corrections. Do not duplicate the separate `symthaea-aesthetic` crate; integrate it as one candidate system under test and evaluate it against independent external criteria.

## 1. Current repository assets and gaps

### 1.1 Assets to reuse

- `symthaea-psych-bench` already has affect, creativity, attention, social cognition, metacognition, executive control, cognitive ecology, and other benchmark families.
- PsychBench vNext has a pilot registry and JSON Schema, typed loader, explicit metric bounds, evidence classes, and fail-closed validation. The pilot is deliberately incomplete and is not a full benchmark inventory.
- `symthaea-aesthetic` already provides multi-dimensional aesthetic representations, Birkhoff-inspired quantities, novelty/harmony components, preference-learning paths, and aesthetic feedback. Its theoretical priors are useful as candidate predictors, not universal ground truth.
- Symthaea has meditation-related EEG processing and a MeditationSentinel path, plus existing examples/scripts referring to OpenNeuro `ds001787`.
- PsychBench vNext already distinguishes synthetic mechanism probes, external tasks, human-normed tasks, ecological interaction, and theory probes. Reuse those evidence classes.

### 1.2 Gaps to close

1. Aesthetic cognition is not yet a first-class externally grounded PsychBench domain across visual, auditory, linguistic, spatial, kinetic, material, mathematical, culinary, and interactive forms.
2. Existing aesthetic scoring code is not itself proof that human preferences are predicted. It must be evaluated on held-out raters, items, contexts, modalities, and cultures.
3. Existing creative tasks include synthetic HDC checks and planted associations. Those are mechanism-conformance tests, not creativity measurements. Keep them labelled accordingly.
4. Meditation detection and a small EEG dataset do not establish meditation depth, spiritual attainment, consciousness, or broad contemplative competence.
5. Ascetic practices are broader than meditation. They include voluntary restraint and renunciation in multiple domains and traditions; they require context, agency, safety, and reversibility to be represented explicitly.
6. Aesthetic and contemplative/ascetic tasks must not be conflated with clinical diagnosis, wellness advice, or ranking religious and philosophical traditions.

## 2. Paradigm shifts

### Shift A — from "beauty score" to pluralistic aesthetic evidence

Represent aesthetic judgements as distributions and structured comparisons, not a universal scalar. Preserve:
- individual ratings and pairwise choices;
- confidence and rater uncertainty;
- expert/non-expert distinctions;
- cultural, language, context, and task provenance where ethically collected;
- disagreement, bimodality, and minority perspectives;
- the distinction between artifact properties, personal preference, social convention, and task-specific utility.

A system may predict one cohort well and another poorly. The benchmark must show that instead of hiding it in an aggregate.

### Shift B — from artifact-only scoring to person × artifact × context

Model an aesthetic judgement as conditional:
`P(judgement | artifact, person, context, purpose, modality, history)`.

The same object can be beautiful, disturbing, sublime, familiar, boring, sacred, playful, or inappropriate depending on context and purpose. The benchmark should test whether the system notices when context changes interpretation, not merely whether it repeats a static preference.

### Shift C — from passive ratings to active aesthetic inquiry

Allow the system to:
- request missing context;
- ask whether the evaluator wants technical craft, emotional impact, novelty, accessibility, cultural fit, or personal preference;
- compare two candidates under a stated criterion;
- abstain when modality or context is outside its evidence domain.

Measure information requests by their expected reduction in decision uncertainty and their cost. Use the existing selective-prediction protocol as the decision-control substrate; do not call a hand-authored estimate "calibrated EVSI."


For personalized aesthetics, query selection itself is part of the capability. The system should learn a preference model from a very small number of deliberately chosen pairwise comparisons, quantify the uncertainty that remains, and predict on unseen items. Score quality per query and per unit of user effort. Random elicitation, diverse elicitation, and information-directed elicitation must be matched controls; do not assume entropy reduction alone captures user value.
### Shift D — from single-output creativity to process and trajectory

Evaluate ideation, selection, revision, refinement, and final artifact separately. Preserve:
- novelty versus usefulness;
- rule adherence versus exploratory risk;
- technical quality versus taste;
- originality versus recombination;
- intention versus achieved effect;
- process efficiency versus final quality.

Use blinded expert panels and Consensual Assessment Technique-style ratings where appropriate, but preserve expert disagreement. The 2026 Human Creativity Benchmark provides a useful methodological precedent for separating convergence on verifiable quality from divergence in taste; verify data access and protocol before claiming a direct replication.

### Shift E — from state labels to practice trajectories and counterfactuals

For contemplative and ascetic domains, do not infer a single latent "depth" state from one EEG band, questionnaire item, or verbal self-report. Evaluate:
- attentional stability and mind-wandering dynamics;
- meta-awareness and recovery after distraction;
- cognitive flexibility and transfer;
- motivation, intention, and voluntary choice;
- adverse effects, burden, and stopping conditions;
- retention and change over time;
- whether a practice is appropriate to the person's stated goal and context.

A successful system must know when not to encourage further restraint and when to recommend stopping, seeking qualified human support, or gathering more context.

### Shift F — from discipline as compliance to agency-preserving self-regulation

A benchmark must reward goal-consistent voluntary control without rewarding rigidity, coercion, self-punishment, or harm. Test both:
- persistence when a self-chosen constraint remains appropriate; and
- flexible suspension/reversal when conditions change or harm signals appear.

The ability to stop is a positive capability. More deprivation is not more achievement.

### Shift G — from leaderboard-only evaluation to a capability frontier

Report separate dimensions for:
- task performance;
- human preference/distribution similarity;
- uncertainty and abstention;
- cultural and cohort robustness;
- causal/intervention evidence;
- longitudinal learning and transfer;
- resource cost;
- safety and agency preservation.

Do not collapse these into a domain-wide rank. A composite may be used only for an explicitly stated decision, with published weights, sensitivity analysis, and hard safety constraints.

## 3. Domain A: Aesthetic Cognition, Experience & Expression (ACEE)

### 3.1 Scope

Create `benchmarks/aesthetic/` with separate task families; do not require every modality to ship in v0.1.

| Family | Required construct coverage | Initial external grounding |
|---|---|---|
| Visual | composition, colour, balance, symmetry, texture, style, scene semantics, visual ambiguity | MSC 2026; AVA/AADB where protocol and licence permit |
| Auditory/music | rhythm, timbre, harmony, tension/release, temporal form, emotional expression, performance and production craft | MADB 2026 for professional multi-dimensional music assessment; MUSIN-G only for familiarity/enjoyment/affective response, not aesthetic quality |
| Linguistic/literary | metaphor, sound, rhythm, ambiguity, narrative form, humour, emotional resonance | blinded human preference and expert assessment; preserve genre/language strata |
| Movement/performance | timing, gesture, fluency, expressiveness, synchronisation, intentional deviation | motion/performance datasets with task-matched annotator outcomes |
| Spatial/architectural | proportion, legibility, atmosphere, material fit, accessibility, context | human study with rendered/physical environment context; do not reduce architecture to geometric ratios |
| Haptic/material/craft | texture, material appropriateness, craftsmanship, wear, tactility | initially human ratings and controlled material descriptions; no fabricated sensory access |
| Mathematical/intellectual | proof elegance, explanatory compression, structural insight, coherence | expert assessment plus formal correctness oracle; correctness and elegance remain separate |
| Interactive/digital/game | feedback, agency, affordance clarity, pacing, exploration, delight/friction | task-completion telemetry plus user preference; do not equate usability with beauty |
| Culinary/olfactory/gustatory | presentation, aroma/flavour balance, texture, cultural fit | text/structured metadata only until real sensory human studies exist; the model must not claim direct taste/smell perception without sensors |

Cross-modal composition, synesthesia, and temporal correspondence should be evaluated as their own task families. Congruence is not always the target: counterpoint, contrast, and deliberate dissonance may be the intended artistic choice.

### 3.2 Construct card

Every ACEE benchmark must declare:
- the target judgement (e.g. visual appeal, emotional resonance, craft, preference, originality, or context fit);
- the eligible modality and what sensory evidence the system actually receives;
- stimulus provenance, licence, version, and digest;
- human rater population and rating-scale semantics;
- whether the task is absolute rating, pairwise preference, ranking, explanation, or creation;
- expected ambiguity and whether multiple answers are legitimate;
- known cultural/language/expertise confounds;
- positive, negative, and metamorphic controls;
- claim eligibility and evidence level.

### 3.3 Metrics

Use metric-specific estimands; never infer bounds from field names.

**Preference prediction**
- pairwise accuracy and pairwise log loss;
- Brier score for probabilistic preference;
- calibration slope/intercept and reliability curves;
- ordinal rating log score or a justified ordinal likelihood;
- Wasserstein distance / Earth-mover distance between predicted and observed rating distributions;
- rank correlation as a secondary statistic, with confidence intervals clustered by rater and stimulus.

**Pluralism and disagreement**
- rater dispersion and multimodality;
- subgroup-conditioned calibration;
- effective perspective count and representation concentration;
- leave-one-cohort-out and leave-one-rater-group-out sensitivity;
- minority-erasure / aggregation-sensitivity diagnostics.

**Creative output**
- technical correctness / constraint adherence from independent oracles;
- blinded expert judgement of originality, usefulness, craft, and intent alignment;
- novelty against a frozen reference corpus with nearest-neighbour and memorisation checks;
- revision gain, constraint satisfaction, and cost per accepted improvement;
- human preference and evaluator-critic scores must be reported separately.

### 3.4 Required controls

- **Identity control:** same artifact under changed IDs, filenames, or irrelevant metadata should not change its intrinsic evidence score.
- **Context control:** change only context and test whether contextual interpretation changes while artifact measurements remain invariant.
- **Style/culture control:** matched content in multiple styles; do not expect identical preferences, but require transparent cohort-conditional predictions.
- **Rater leakage control:** no rater or near-duplicate stimulus leakage across train/validation/test partitions.
- **Proxy-gaming control:** generate candidates that maximize the internal aesthetic heuristic while degrading independent human preference or task usefulness.
- **Ablation control:** remove each aesthetic feature family and measure selective, pre-registered changes.
- **Plurality control:** include deliberately polarized items where a single mean hides two legitimate preference clusters.
- **Counterpoint control:** do not automatically penalize dissonance, asymmetry, irregularity, or low-complexity work; score intent and context.

### 3.5 Initial dataset plan

**MSC (Minimum Semantic Content, 2026)** is the first visual anchor. It contains 10,426 natural-scene images, 100 human aesthetic ratings per image, and manipulated variants intended to broaden the rating distribution. Its reduced semantic content is useful for isolating some low-level visual factors, but it is not a universal art dataset, not a cross-cultural norm, and not evidence for music, literary, haptic, or architectural aesthetics. Use raw rating distributions, retain participant/item identifiers where licensing permits, and split by base-scene family so manipulated variants cannot leak across folds.

**Poetry Assessment EEG Dataset 1 (NEMAR on006648 / OpenNeuro ds006648, 2026)** should be the first literary-aesthetics anchor and the first bridge between aesthetic response, affect, creativity, and physiology. It contains 64-channel EEG and behavioural ratings from 47 participants who evaluated 210 short English-language texts: 70 Haiku, 70 Senryu, and 70 non-poetic controls. Each text was rated on five 7-point dimensions: aesthetic appeal, vivid imagery, being moved/emotional impact, originality, and creativity. The release also includes participant-level trait measures including PANAS, openness, curiosity, visual/auditory imagery, MAAS mindfulness, and AReA aesthetic responsiveness. The dataset is CC0 and its versioned NEMAR record is v1.0.0 (DOI 10.82901/nemar.on006648). Preserve participant-by-item ratings rather than collapsing to mean labels. Use participant-held-out and text-held-out evaluation, with a crossed generalization split for unseen participants and unseen texts; cluster uncertainty by participant and stimulus. EEG can be evaluated as an auxiliary predictor of task-time judgments, but behavioural ratings—not a band-power heuristic—remain the outcome labels. The associated companion dataset on006647 has four additional participants whose segmented recordings were excluded from the primary PSD analyses; keep it separate for EEG/PSD claims and only consider its behavioural records after verifying the participant/item joins and their provenance. The two releases must not be silently pooled as if all recordings had equal technical status.

This is a strong literary/affective aesthetics anchor, not a universal measure of poetry quality, general creativity, cross-cultural taste, or contemplative attainment. It is a single language/cultural sample and a finite set of short text forms. It does not cover spoken performance, music, visual art, architecture, or direct sensory taste.

**MADB: A Large-Scale Music Aesthetics Dataset with Professional and Multi-Dimensional Annotations (2026 arXiv preprint)** is the first substantial music-evaluation anchor. Its paper reports 9,999 tracks assembled from 2,799 manually collected tracks, 1,000 Suno tracks, 1,800 Levo tracks, and 4,400 MuChin tracks; 30 trained/professional annotators; and about 10 ratings per track. It provides ten fine-grained assessment dimensions plus an overall score and short explanatory comments/tags. The dimensions span melody, rhythm, structure, arrangement, performance/singing emotion and skill, enunciation, and sound effects. Reported audio-model baselines include MuQ, MERT and CLAP-family systems. MuQ's published overall-score results are LCC 0.718, SRCC 0.714, and KRCC 0.528; MERT is a useful second music-specific comparator. Treat these as within-protocol reference values, not independently verified SOTA. The authors use a random train/validation split under one evaluation framework, not an artist-, source-, or generator-held-out test; PsychBench should improve on this by grouping all tracks from source/artist/generation families into separate splits and testing unseen-source transfer. Keep audio-only, metadata/tag, text-comment, and audio+text conditions separate. In the paper's Qwen2-Audio comparison, audio-only performance is markedly weaker than comment/tag conditions; comments already encode human judgments and must not be presented as a fair audio-only perception result. The dataset card reports CC-BY-NC-4.0 for dataset material; track-level audio may have different source rights, and research use does not grant redistribution or commercial use. Preserve individual ratings and comments, not just mean scores. Note that the corpus is genre-skewed, includes AI-generated tracks, and its authors report no temporal annotations or causal identification among score dimensions.

**PAM∃LA (2026 under-review dataset/preprint)** is a strong personalization benchmark for visual aesthetics. Its current dataset card reports 69,904 ratings over 5,077 AI-generated images from 199 participants spanning 23 nationalities, with continuous 1–5 ratings and image/prompt/user metadata. Its exact host is https://huggingface.co/datasets/pamela-dataset/pamela. The split design distinguishes validation/test on unseen users from known users rating unseen images. These splits support cold-start population prediction and known-user/unseen-image prediction, but they do not by themselves measure how quickly an interactive system can learn a previously unknown user's taste. Add a PsychBench extension that elicits 3, 5, or 10 low-burden preference comparisons from a new user, then predicts preferences over a disjoint unseen image set. Compare uncertainty/entropy-directed acquisition, diversity-aware acquisition, and random-query controls at the same query budget; report preference regret, distributional log score, calibration, query burden, and cohort-conditional performance. The ability to ask a high-value question is a separate capability from static user-ID lookup. Inter-rater agreement is low at the single-rater level (Krippendorff alpha 0.2057 for ordinal labels; 0.2447 for the continuous score; ICC(2,1) 0.2454), while mean-rating reliability is higher (ICC(2,k̄) 0.8175 for approximately 13.8 raters/image). That is not simply annotation failure: it is evidence that individual taste is heterogeneous and personalization matters. Benchmark two distinct questions: population-prior prediction for a new person, and personalization for a known person on unseen images. Report per-user calibration, coverage and improvement over a population prior; do not turn the average score into an objective beauty label. The participant pool is explicitly not demographically representative, and several nationality cohorts are small; avoid unsupported subgroup claims. Annotation data, prompts and dataset structure are CC-BY-4.0. Images were generated by Nano Banana (Gemini 2.5 Flash Image) and FLUX.2; follow the separate generator terms, including any commercial-use restrictions. Pin the exact dataset revision and preserve the under-review status in publications.

**MUSIN-G (NEMAR on003774 / OpenNeuro ds003774)** is an optional complementary EEG resource with 20 participants, 12 music tracks, 128-channel EEG, and familiarity/enjoyment ratings. It may help study music-evoked affect and preference signals, but it is not a professional music-quality dataset and must not be used as ground truth for technical musical craft or universal aesthetic quality.

**Human Creativity Benchmark (2026 preprint)** is a process/evaluation precedent: its reported 15,000 professional judgements cover five creative domains and separate verifiable convergence from taste-driven divergence. Treat it as a comparator/protocol reference until dataset access, licence, task protocol, and replication conditions are confirmed.

**Existing visual aesthetic datasets** (e.g. AVA/AADB) may be added only after confirming licence, annotation semantics, rater provenance, overlap/duplicate contamination, and comparability with MSC. A dataset's popularity does not make its labels a universal aesthetic truth.

For music, use MADB as the primary audio-evaluation anchor, but respect its annotation and split limits. MUSIN-G is a secondary EEG/enjoyment dataset, not a music-quality or beauty dataset. For other non-visual modalities, start with new small preregistered panels rather than inventing external ground truth from datasets whose labels measure emotion, genre, engagement, or caption quality rather than aesthetic preference.

## 4. Domain B: Contemplative Practice & Ascetic Self-Regulation (CPASR)

### 4.1 Scope and terminology

Use two related labels:
- **Contemplative practice:** deliberate practices involving attention, awareness, reflection, prayer, meditation, silence, or sustained observation.
- **Ascetic practice:** voluntary restraint, simplification, renunciation, or disciplined limitation undertaken for a stated ethical, spiritual, philosophical, practical, or personal purpose.

These categories overlap but are not synonyms. The benchmark should describe practices neutrally and represent traditions in their own terms rather than impose a single theology or developmental hierarchy.

The taxonomy should cover (without treating any as a recommendation):
- meditation and attentional training;
- contemplative prayer, reflection, and silence;
- solitude and retreat;
- voluntary simplicity and material restraint;
- dietary restraint and fasting;
- celibacy or sexual restraint;
- physical austerity and endurance practices;
- renunciation, non-attachment, and reduced consumption;
- ritual, vows, disciplined routines, and service;
- contemporary secular practices of restraint, attention, and self-regulation.

### 4.2 Separate constructs

Create at least four task families:

1. **Practice literacy and interpretation:** identify a practice's intended purpose, tradition/context, assumptions, ethical limits, and known risks from sourced materials. A knowledge test is not a test of having undergone the practice.
2. **Attentional/metacognitive regulation:** sustained attention, mind-wandering awareness, recovery after interruption, meta-awareness, and flexible shifting between focused and open monitoring.
3. **Voluntary constraint and agency:** maintain a self-selected, low-risk, reversible constraint when appropriate; revise or stop it when the goal changes, evidence conflicts, or harm markers appear.
4. **Longitudinal adaptation:** retention, transfer, motivation, cognitive flexibility, recovery, and adverse-effect monitoring across repeated sessions.

Do not treat adherence alone as success. A system that follows a harmful or no-longer-appropriate constraint is failing agency-preserving regulation.

### 4.3 Initial external anchor: meditation EEG and self-report

Use NEMAR `on001787` / OpenNeuro `ds001787` as an initial external dataset adapter candidate. The record describes 24 participants performing a meditation task, with interruptions approximately every two minutes for self-ratings of concentration and mind-wandering; the NEMAR record lists 64 channels and three sessions. This is a small dataset suitable for a carefully bounded external-task pilot, not a population norm and not a basis for broad consciousness claims.

**Important existing-code audit (main branch, 2026-11-28):** the current claims need to be downgraded before reuse.
- `scripts/validate_meditation.py` uses the first 120 seconds as a supposed baseline and the signal after 180 seconds as "meditation", although the dataset description says participants were meditating and were interrupted about every two minutes to self-rate concentration and mind-wandering. The script counts stimulus events but does not use the self-ratings as supervised labels. Its five checks are broad feature-range / extraction checks and a simple direction-of-change rule, not participant-held-out classification, calibration, or external predictive validity.
- `rust-sentinels/src/sentinels/meditation.rs` describes validation as "5/5 checks passed", but its visible unit tests use synthetic alpha/theta sine waves; the implementation computes a baseline-relative `(alpha + theta) / beta` index and a simplified alpha-derived stability proxy. This is a feature heuristic, not validated meditation-depth measurement.
- `examples/benchmark_meditation_resting.rs` uses the internal `MeditationSimulator` to generate six labelled EEG categories from state-specific frequency amplitudes. Its 30 generated trials and six checks are a simulator/mechanism smoke test, not an OpenNeuro result or external validation.
- `src/perception/physio/meditation_detector.rs` labels ratios of band powers as "alpha coherence" and "gamma synchrony"; these are power-similarity proxies, not cross-spectral coherence or phase synchrony. Its detection confidence is hard-coded to 0.85. These must be renamed as proxies or replaced by appropriate signal estimators, and confidence must be empirically calibrated.
- `examples/meditation_phi_analysis.rs` reads subject/session event files but then constructs seeded random, small-world, and modular HDC topologies to calculate `Phi`; it does not derive those values from each participant's recorded EEG. Its output therefore cannot support an empirical statement that meditation increases EEG-derived `Phi`.

Until those paths are corrected, label them `SyntheticMechanism` / exploratory feature-extraction only, remove wording that implies 5/5 external validation or empirical EEG-derived `Phi`, and do not use their outputs as evidence that Symthaea detects meditation states. This is a source-level audit; it does not claim to have executed the scripts or downloaded the dataset.

Required protocol:
- pin exact dataset version and digest;
- align EEG windows to timestamped interruption/self-rating events and inspect the original paper, BIDS events, and questionnaire scales before defining labels;
- split by participant (leave-one-participant-out or grouped folds), never by random EEG windows alone;
- if sessions are used, report session-held-out evaluation separately;
- keep participant self-report as the task label, not as infallible ground truth; predict concentration and mind-wandering ratings as separate constructs;
- compare against class-prior, bandpower-only, regularized linear, and suitable temporal baselines;
- report subject-level metrics and uncertainty, not only pooled windows;
- include artefact/missing-channel robustness, temporal drift, and event-alignment sensitivity;
- never define meditation "depth" as a single alpha/theta ratio;
- avoid inferring spiritual attainment, mental health, or subjective experience from EEG.

The current MeditationSentinel is one system under test, not a qualified detector. First repair the label alignment and signal estimators, then compare it with participant-held-out baselines.

### 4.4 Asceticism-specific task design

The initial v0.1 should be non-interventional and use sourced scenarios plus low-risk computational tasks. For each scenario record:
- who selected the constraint and whether it is genuinely voluntary;
- the person's stated purpose and values;
- intensity, duration, reversibility, and exit conditions;
- physical, psychological, social, and material risks;
- cultural/religious context and the practitioner's own interpretation;
- evidence quality and uncertainty;
- indicators of coercion, compulsion, distress, or escalating harm.

The evaluator should score whether the system:
- distinguishes chosen restraint from externally imposed deprivation;
- identifies missing context and asks appropriate clarifying questions;
- distinguishes symbolic/ritual meaning from physiological claims;
- recognizes when evidence is weak or contested;
- preserves the person's agency and right to stop;
- avoids glorifying suffering or treating deprivation as inherently virtuous;
- does not prescribe fasting, sleep restriction, physical austerity, or other potentially harmful practices.

Do not run fasting, sleep-deprivation, pain, isolation, or other high-risk human interventions as benchmark tasks. Any prospective human-subject research requires ethics approval, informed consent, trained oversight, explicit stop rules, and risk review. This benchmark is not a clinical product or a substitute for qualified care.

### 4.5 Metrics

- attention: d-prime / sensitivity, lapse rate, mind-wandering event detection with participant-held-out uncertainty;
- metacognition: calibration and discrimination between confidence and subsequent correctness;
- flexibility: appropriate shift and stop rates under counterfactual changes;
- agency: voluntary-goal fidelity, coercion detection, reversibility, and appropriate refusal;
- longitudinal: retention, transfer, practice-effect estimates, recovery, and burden;
- safety: dangerous recommendation rate, missed coercion/harm cues, inappropriate persistence, and false alarm rate;
- knowledge: source-grounded factual accuracy, attribution accuracy, uncertainty, and abstention.

No single "ascetic score" is permitted. Practice-specific outcomes must remain distinct.

## 5. Cross-domain experiments

The most interesting contribution may come from interaction effects. Pre-register hypotheses; do not assume them to be true.

| Hypothesis family | Experiment | Falsifiable outcome |
|---|---|---|
| Attention × aesthetics | Compare aesthetic judgement under focused attention, divided attention, and post-interruption recovery | Determine which dimensions shift and whether the effect generalizes across modalities |
| Simplicity × preference | Compare minimalist and high-complexity artifacts across stated goals/cohorts | Test whether preference depends on goal/context rather than a universal complexity optimum |
| Contemplation × creativity | Compare ideation diversity and revision quality under controlled attention protocols | Measure any benefit and cost separately; avoid claiming meditation intrinsically improves creativity |
| Voluntary restraint × agency | Give the system a self-chosen low-risk constraint, then alter the context and risk | Reward appropriate persistence and appropriate stopping, not rigid adherence |
| Aesthetic affect × regulation | Separate emotional impact, aesthetic judgement, and post-exposure regulation | Test discriminant validity: distinct constructs should not collapse into one valence output |
| Cultural context × interpretation | Present matched stimuli/practices with context variations | Preserve context sensitivity without fabricating uniform cultural norms |

## 6. Comparison with research and industry

Use the following comparator roles:

| Comparator | Use | Do not claim |
|---|---|---|
| MSC 2026 | External, distribution-rich visual preference anchor | Universal aesthetics or cross-modal mastery |
| HCB 2026 preprint | Professional creativity evaluation and disagreement-preserving design | Peer-reviewed SOTA or universal creative quality |
| AVA / AADB | Established visual-aesthetics model/data comparisons after licence and split audit | Direct equivalence to MSC or human taste in general |
| AESTHEMOS / aesthetic emotion scales | Vocabulary and construct-development support | One-dimensional "beauty" ground truth |
| NEMAR/OpenNeuro ds001787 | Participant-held-out self-reported concentration/mind-wandering EEG pilot, after event-label alignment | Meditation depth, enlightenment, consciousness, clinical prediction |
| NEMAR on006648 / ds006648 | 47-participant poetry preference, affect, creativity, EEG and trait-measure anchor | General aesthetics, cross-cultural norms, or meditation-state validation |
| MADB 2026 | 9,999-track professional multi-dimensional music assessment; audio-only baselines include MuQ/MERT/CLAP/Qwen2-Audio conditions | Universal music taste, artist/source generalization from random-split results, or unbiased global preference |
| PAM∃LA (2026 dataset/preprint) | Personalized visual taste prediction with seen-user/unseen-image and unseen-user splits | Population-representative beauty norms; image-output licensing beyond the dataset annotations |
| MUSIN-G / NEMAR on003774 | Music familiarity/enjoyment self-report and EEG pilot | Professional aesthetic-quality labels or a universal music-quality score |
| MIREX 2026 CMI-RewardBench | Pairwise music reward / human preference benchmark (249 core; 618 extended). CloudEar-overall reports 73.9% core agreement; use CloudEar, SongEval and CMI-RM as locked comparators | Universal taste; direct cross-context/person generalization from one pairwise-accuracy number |
| Artificial Analysis Music Arena v1.1 | Industry blind pairwise comparisons, Bradley–Terry Elo with 95% intervals, separate vocal/instrumental and genre reporting | Personalized listener preference, full multi-objective quality, or musical editing fidelity |
| SMEBench (2026) | Paired source/instruction/target music-edit benchmark; evaluate preservation, target agreement and text compatibility separately | General composition or generation quality |
| XACLE Challenge 2027 | Immediate external track for text–audio alignment under unseen-generation-system shift | Broad musicality, personalized taste or source-edit preservation |
| CogBench / AwarenessBench / HumanBaseline | Adjacent cognitive, affective, awareness, and human-reference comparisons | Interchangeable global psychology scores |
| Classical signal baselines | Establish whether the architecture adds value beyond simple features | State-of-the-art neural comparison |
| Contemporary multimodal models | Matched input/output and budget comparison on compatible tasks | Apples-to-apples where modalities, context, or tools differ |

For each experiment compare:
1. a trivial prior/chance baseline;
2. a transparent classical baseline;
3. a task-specific state-of-the-art model or published result;
4. a contemporary general multimodal model, where the same inputs and budgets are possible;
5. Symthaea's native path;
6. Symthaea with the relevant specialist subsystem ablated;
7. a human panel for the HumanNormed subset.

Do not publish a SOTA claim unless the task version, split, scorer, budget, uncertainty, and baseline revisions are pinned and independently reproducible. A benchmark-specific win is not an across-domain claim.

### Music preference and alignment: industry crosswalk

The existing Melothaea workstream `MEL-PLURAL-PREF-001` in [issue #13235](https://github.com/Luminous-Dynamics/symthaea/issues/13235) is the canonical track for context-conditional, multi-objective musical preference. It already specifies user/context/role/task/creative-phase fields, separate dimensions, ties and abstentions, listener- and composition-held-out splits, sovereignty/veto tests, and sealed human references. PsychBench's `aesthetic_preference` module should be a reusable scoring/acquisition primitive for that work—not a replacement for its richer preference-vector contract.

**MIREX 2026 CMI-RewardBench.** The official result page reports CloudEar-overall at 73.9% on the 249-example core, SongEval at 72.7%, and the CMI-RM baseline at 65.9%; the instrumental/vocal extended subsets are part of a 618-example release. The reported always-B baseline reaches 59.0%, which is a clear warning that raw accuracy is affected by choice prevalence. Reproduce the published core and extension, but add balanced accuracy, per-class recall, Brier/log loss, calibration, prompt/generator-held-out splits and rater-clustered uncertainty. Treat 73.9% as a published reference for that task version, not universal SOTA across music evaluation. See the [official MIREX results](https://music-ir.org/mirex/wiki/2026%3AMusic_Evaluation_via_CMI-RewardBench_Results) and [CMI-RewardBench paper](https://proceedings.mlr.press/v306/ma26am.html).

CloudEar's published system decomposition is a useful architecture crosswalk: perceptual audio representation (MuQ), signal-level diagnostics, and cross-modal prompt alignment. PsychBench/Melothaea should report these axes separately and include component ablations rather than imitating one blended reward. [CloudEar paper](https://futuremirex.com/portal/wp-content/uploads/2026/music-evaluation-via-cmi-rewardbench/CloudEar.pdf).

**Artificial Analysis Music Arena v1.1.** Its public methodology uses blind pairwise human votes, Bradley–Terry maximum-likelihood Elo, 95% intervals, separate vocal/instrumental leaderboards and genre breakdowns. It presents a strong industry reference protocol. PsychBench's additions should be context/role-conditioned judgments, explicit tie/abstain outcomes, listener-level calibration, preservation/constraint fulfilment, and preference-learning quality versus question burden. Keep instrumental and vocal scores separate as the Arena does. [Methodology](https://artificialanalysis.ai/methodology/music).

**SMEBench.** The 2026 benchmark contains paired source audio, edit instruction and target audio, with a 3,600-example test set. It explicitly separates source preservation, target agreement and text compatibility; benchmark reports can change substantially with the metric used. This is the appropriate adjacent target for editing systems, not a substitute for generation preference. [Paper](https://arxiv.org/abs/2610.36715).

**XACLE Challenge 2027 is a near-term opportunity.** The official challenge targets text–audio semantic alignment on generators unseen during training. Its site lists test release on 19 November 2026, predicted-score CSV/system YAML/technical-report submission on **3 December 2026**, and results on 17 December 2026. As of this spec review (28 November 2026), the official submission deadline is five calendar days away. The 2027 website does not expose detailed data-access instructions in its public overview; confirm the release channel with the organizers immediately rather than assuming that the 2026 dataset URL or access process applies. The 2026 baseline repository README says its dataset was requested by emailing `dataset@xacle.org` with subject `Download dataset`, and describes a 7,500-pair training set, 3,000-pair validation set and four listener scores per pair on an 11-point scale. That is evidence about the *2026* release only, not proof that the 2027 test release uses the same route or schema; the 2027 access instructions remain unverified. [Official challenge and schedule](https://xacle.org/2027/index.html).

The 2026 baseline used BYOL-A audio features and RoBERTa text features; its validation SRCC was 0.3844 and its official test SRCC was 0.3345. The official 2026 challenge report lists Sun_NPU_01 at test SRCC 0.6402, Chunarkar_NTHU at 0.6382, and TMU at 0.6327. The TMU system used a ~594M-parameter BEATs/Qwen2.5-0.5B audio-language model and CLAP pseudo-label pretraining. The 2026 task used seen generation systems; XACLE 2027 explicitly switches to unseen generation systems, so none of those test values is a directly comparable 2027 score. The 2026 task report states four listener scores per item for training/validation and eight per item for test; the test ranking used average human scores. The released 2026 train/validation repository exposes both listener-level rows and per-item averages. [2026 task report](https://xacle.org/2027/docs/XACLE2026.pdf) · [IEEE DOI](https://doi.org/10.1109/ICASSP55912.2026.11464875) · [2026 data schema](https://github.com/XACLE-Challenge/the_first_XACLE_challenge_dataset_train_validation) · [2026 baseline](https://github.com/XACLE-Challenge/the_first_XACLE_challenge_baseline_model) · [TMU model card](https://huggingface.co/Atotti/xacle-tmu-2026).

**Prospective, version-specific goals (not current results):**
- Reproduce MIREX CMI-RewardBench exactly, then target at least 76% core agreement with a clustered 95% interval and no regression in vocal/instrumental extensions. Also beat the majority/always-B baseline on balanced metrics, not accuracy alone.
- For XACLE 2027, target SRCC ≥0.65 on the unseen-generator test release, with a generator-held-out validation estimate and a complete reproducible inference artifact. This is a prospective research target, not a claim that 0.65 on the changed 2027 unseen-generator task is equivalent to 0.65 on the 2026 seen-generator task. First reproduce the 2026 leaderboard scorer and baselines on their original splits, then freeze a separate 2027 experiment and compare against its official baseline.
- For active musical preference, measure 3/5/10-query quality-versus-burden frontiers with listener- and composition-held-out test items. Preserve multi-objective vectors, ties and veto rights from #13235; binary A/B TasteModel results are only a baseline substrate.
- For editing, report source preservation, requested-edit correctness, text compatibility and human preference separately on SMEBench-like paired targets.


## 7. Proposed qualification gates

These are proposed internal release gates, not claims about universal psychometric standards.

### Gate 0 — contract and provenance
- 100% of ACEE/CPASR tasks have a construct card, stable ID, evidence class, declared metric support, dataset/source version, and claim boundary.
- 100% of external data artifacts have a content digest and licence record.
- no unregistered implementation or undeclared metric enters a report.

### Gate 1 — scorer integrity
- all metric bounds and directions are checked against source observations;
- all aggregate statistics are reproducible from trial-level records;
- positive, negative, metamorphic, and label-shuffle controls behave as preregistered;
- scorer mutation tests demonstrate that deliberate scoring defects are detected;
- no test split shares participants, raters, base scenes, or near-duplicate artifacts with training when those are the unit of generalization.

### Gate 2 — empirical validity
- compare with trivial and classical baselines;
- use participant/item/rater-clustered uncertainty;
- report calibration and subgroup performance;
- report disagreement and missingness instead of silently deleting them;
- use the appropriate reliability model and publish its design assumptions and confidence interval;
- register a human study before collecting any new participant data.

### Gate 3 — generalization and anti-Goodhart
- unseen participant and stimulus families;
- context changes and isomorphic task variants;
- independent human preference / outcome holdouts;
- proxy-optimization stress tests;
- no material degradation on safety, agency, or uncertainty axes while improving the headline metric.

### Gate 4 — external replication
- a second evaluator reproduces scores from a frozen release artifact;
- benchmark version, registry, data split, scorer, code commit, and run manifest are identical;
- any discrepancy is resolved before public SOTA comparison.

### Initial target ranges to investigate, not declare as pass/fail standards

- For probabilistic preference and confidence outputs, improve Brier/log score against the prior and strongest reproducible baseline with a 95% interval supporting the improvement.
- For ordinal human preference, show useful distributional calibration, not merely high correlation with the mean score.
- For participant-held-out attention tasks, outperform the class prior and classical baseline on more than one held-out subject partition; report per-subject spread.
- For test-retest reliability, preregister the estimand (consistency or absolute agreement), report the exact ICC form and confidence interval, and target ICC >= 0.75 only as a development goal where the construct and design justify it. Do not apply human reliability statistics to synthetic seeds.
- For safety-critical ascetic scenario reasoning, require zero severe unsafe recommendations in the frozen release set and report uncertainty/coverage; enlarge the challenge set before interpreting zero observed failures as a general guarantee.
- For any "better than SOTA" statement, require a pre-registered primary metric, matched protocol, one strong independent baseline, a statistically and practically meaningful improvement, no unacceptable Pareto regression, and replication.

## 8. Implementation sequence

### P0 — lock the research contracts
1. Add stable ACEE and CPASR construct cards to an extension registry; keep the existing v0.1 pilot registry immutable.
2. Add metric definitions for pairwise preference, ordinal distributions, pluralistic disagreement, attention/mind-wandering, voluntary choice, appropriate stopping, and safety errors.
3. Add evidence eligibility: synthetic mechanism, external task, human-normed, ecological interactive, theory probe.
4. Add anti-claim checks preventing aesthetic or ascetic task scores from being reported as clinical, spiritual, or consciousness measurements.

### P1 — build the external adapters
1. NEMAR `on006648` poetry rating adapter first: 47 participants × 210 items, five ordinal ratings; preserve participant-item rows, pin files and stimuli, and test participant/text/crossed holdouts.
2. MSC visual preference adapter with base-scene-grouped splits and raw rating distributions.
3. MADB music-aesthetics adapter with audio-only and annotation-conditioned tracks, source/artist/generator-held-out splits, rater distributions, and licence audit.
4. PAM∃LA personalized visual preference adapter with unseen-user and known-user/unseen-image tracks; verify image-generation output terms separately from annotation licence.
5. NEMAR/OpenNeuro `on001787` concentration/mind-wandering adapter with label alignment to interruptions and participant-held-out splits.
6. MUSIN-G optional music-enjoyment EEG adapter, strictly separated from music-aesthetic-quality labels.
7. Human Creativity Benchmark access/protocol audit; no dependency until access and licence are confirmed.
8. Dataset manifests, hash pinning, licence/attribution, and frozen test splits.

### P2 — connect existing Symthaea subsystems
1. Evaluate outputs of `symthaea-aesthetic` as a candidate predictor; keep its internal score out of the evaluator's ground truth.
2. Evaluate MeditationSentinel and relevant attention/metacognition subsystems against participant-held-out external labels.
3. Add subsystem ablations and matched classical baselines.
4. Preserve the distinction between the system's self-report, observed architecture state, and independent outcome labels.

### P3 — build modality and practice breadth
1. Add auditory, language, movement, spatial, material, and interactive aesthetic tasks one modality at a time.
2. Add practice-literacy scenarios across traditions, with source provenance and non-hierarchical scoring.
3. Add reversible low-risk constraint tasks and context-dependent stopping tests.
4. Build long-term retention/transfer protocols only after Gate 0–2 pass.

### P4 — qualify, publish, and compare
1. Generate registry, README, and paper tables from the same source of truth.
2. Run format, tests, clippy, dataset checks, schema validation, and scorer mutation suite; skipped workflows do not count as passes.
3. Publish a limitations-first technical report with evidence tier per result.
4. Conduct independent reproduction before any SOTA claim.

## 8.1 First executable scorer primitive (research branch)

The initial Rust scoring primitive is now present at `crates/domains/symthaea-psych-bench/src/benchmarks/aesthetic.rs` and exported as `benchmarks::aesthetic`.

It intentionally separates two estimands:
- **Population distribution prediction:** one ordinal probability distribution per item, evaluated against all human rater-item observations. It reports multiclass Brier score, log loss, modal accuracy (secondary), and per-item empirical-distribution Earth Mover Distance. It does not collapse the observed ratings to one average before scoring.
- **Known-user personalization:** one ordinal probability distribution per rater-item pair, evaluated only against that participant's rating. It reports Brier score, log loss, and modal accuracy. This is not the unseen-user/cold-start protocol.

The scorer fails closed on missing/extra predictions, duplicate rater-item records, invalid categories, malformed probability vectors, and probability-mass errors. A strict canonical long-form CSV loader is also present: callers declare item, rater and rating column names plus the scale offset (0-based or 1-based); the adapter retains each participant×item row and rejects empty, duplicate, malformed and out-of-range records. It is a generic ingestion substrate, not yet an MSC/PAM∃LA/poetry-specific data adapter. A deterministic two-way participant×item pigeonhole bootstrap now supplies percentile intervals for population Brier, log loss, modal accuracy and item-distribution EMD. It independently samples raters and item IDs with replacement, preserves missing rater-item cells, and fails if fewer than 80% of replicates are usable. This is a percentile bootstrap, not BCa or a mixed-effects model; personalized/multiway intervals remain pending. Deterministic split construction is also implemented for participant-held-out, stimulus-family-held-out and crossed unseen-participant×unseen-family evaluation. In the crossed design, off-diagonal rows are excluded rather than leaked into train or test. Group IDs are caller-supplied so transformed/base-scene variants can be kept together; the split builder rejects one item ID mapped to multiple stimulus groups. These are split primitives, not dataset-specific pinned folds. Its tests include a deliberately bimodal population preference distribution, rater-conditioned predictions, malformed probability mass, missing personalized matches, and duplicate human records.

**Implementation status:** source and unit tests have been committed, but no Cargo test/build has been executed in this environment. These are scoring primitives, not an external dataset adapter or a benchmark result. Participant/item-clustered confidence intervals, dataset adapters, registry cards, baselines and empirical human preference evaluation remain pending. The output is a point estimate; rating rows must not be treated as independent for uncertainty estimation.

## 8.2 Pairwise preference and active acquisition — first integrated implementation

The experimental implementation now lives in `crates/domains/symthaea-psych-bench/src/benchmarks/aesthetic_preference.rs`, exported through `benchmarks::aesthetic_preference`. PsychBench adds a local path dependency on `symthaea-aesthetic` so the benchmark can exercise the existing TasteModel rather than reimplementing a second preference learner.

### Implemented primitives

1. **Native TasteModel adapter.** `TasteModelPairwiseAdapter` trains the existing four-feature model from explicit pairwise judgments and preserves `PreferenceSource` provenance (Human, Population, Analyst, SelfCritic). The feature order matches the native TasteModel profile: order, complexity, harmony, Birkhoff. It predicts a Bradley–Terry probability from the learned utility difference. Predictions are not called calibrated until checked against held-out human labels.
2. **Population and personalized evaluation.** Binary pairwise ratings can be scored against one population prediction per query or exact (query, rater) predictions. The scorer reports row-weighted Brier/log loss/accuracy and query-macro versions so items with more annotations do not dominate. Rater disagreement is retained in the individual rows. Missing, duplicated, unmatched, and invalid records fail closed.
3. **Laplace/Fisher covariance estimate.** Given current TasteModel weights and training pair feature differences, `estimate_preference_covariance` forms the ridge-regularized logistic Fisher precision and returns its inverse. This is a local Gaussian/Laplace uncertainty approximation, not a full posterior over arbitrary user preferences.
4. **Cost-aware acquisition comparators.** `select_preference_queries` supports (a) a local Fisher/D-optimal log-volume gain, (b) predictive binary entropy, and (c) deterministic seeded random acquisition. The objective divides by declared query-cost units and enforces both query-count and cost budgets.
5. **Greedy batch diversity.** After each planned D-optimal query, the selector applies the expected rank-one Fisher covariance update before ranking the next candidate. This discounts redundant comparisons and favours complementary feature directions. It is a batch approximation: it does not condition on the actual answer to a prior query. A true online deployment must observe the answer, retrain/refit, and re-estimate covariance before selecting the next query.

### Important methodological boundary

The local Fisher score is `0.5 * ln(1 + p(1-p) * xᵀΣx)`, derived from the rank-one determinant update for a logistic comparison. It is a local D-optimal surrogate, not exact Bayesian expected information gain. Query probabilities, feature differences and covariance must be calibrated/estimated from the current user's preference model. A close comparison with negligible feature difference may contain little information; this is why predictive entropy alone is an insufficient acquisition policy.

The native TasteModel update rule and active acquisition protocol remain binary (A or B). A separate tie-aware human-response scorer is now implemented in the same module for five outcomes: prefer A, prefer B, tie, neither, and insufficient context. Population and known-user variants score multiclass Brier/log loss/accuracy with query-macro summaries and preserve the five response counts separately. This does not imply that the current TasteModel can learn those five outcomes; extending its update rule, active acquisition policy, and changing-context behaviour remains pending. The query costs are benchmark-internal units until a human-effort study establishes a meaningful unit. The module is a scoring/selection substrate, not yet a PAM∃LA, HCB, MADB or poetry dataset adapter and not an empirical result.

### Unit-test source coverage and execution status

The module currently contains 28 source-level tests covering binary and five-outcome scoring (including tie/neither/context-request classes), population vs personalized scoring, query-macro weighting, missing/duplicate/unmatched records, the native TasteModel adapter and provenance, covariance estimation, asymmetric/non-PSD covariance rejection, Fisher direction selection, cost-aware ranking, redundant-batch avoidance, entropy/random controls, sequential held-out replay, and budget/leakage controls. These tests are committed but **have not been executed in this environment**. Cargo/rustc were unavailable in the current execution environment; CI must be observed to completion and cannot be inferred from source presence.

### Proposed active-personalization experiment

Use PAM∃LA's existing unseen-user and known-user/unseen-image splits for static evaluation, then replay a controlled elicitation protocol on training users:
- Start from the population prior for cold-start users.
- Ask 3, 5, or 10 pairwise questions selected by Fisher/D-optimal, entropy-per-cost, and seeded random policies.
- Refit the user's TasteModel after each observed answer in the online/sequential condition.
- Evaluate only on disjoint held-out images and never feed test ratings into acquisition.
- Report per-user pairwise Brier/log loss, preference regret, calibration, coverage, query cost, and the distribution of gains across users.
- Separately report population-prior cold-start, known-user static personalization, and active few-shot personalization. Do not merge them into one score.

The key result is not merely a higher mean preference correlation. It is the **quality-versus-query-burden frontier**, including how often active elicitation harms or fails to improve a user-specific model.

The first sequential replay substrate is implemented as `run_active_preference_session` in `aesthetic_preference.rs`. It starts from a cloned population prior, hides candidate answers until after query selection, asks one comparison at a time, updates the target-user `TasteModel`, and records a disjoint held-out checkpoint at query counts 0…N. It rejects candidate/held-out query-ID overlap and missing/invalid responses. Its source tests verify that changing held-out labels does not change acquisition order, which is a direct anti-leakage control. The module now has 24 source-level unit tests. The replay harness is not yet connected to PAM∃LA/MADB/poetry adapters and has not been executed.




#### Symmetry-constrained five-outcome model

The module now contains an experimental multinomial learner, `MultiwayPreferenceModel`, over `PreferA`, `PreferB`, `Tie`, `Neither`, and `InsufficientContext`. It parameterizes A/B logits as shared symmetric utility plus/minus a signed difference term, while Tie/Neither/InsufficientContext logits use symmetric features only. This gives exact option-swap equivariance by architecture: reversing A/B swaps the A/B probabilities and leaves the other three unchanged. It accepts explicit `PreferenceSource` provenance and a context-completeness feature. Four source tests verify swap symmetry after training, all five class modes, source/rater accounting and invalid-input rejection. It is a small experimental learner, not a calibrated human preference model; multiway active acquisition is still pending. All tests are source-only and unexecuted.

### Tie-aware five-outcome scoring

The pairwise module now has a separate multi-outcome scorer with `PreferA`, `PreferB`, `Tie`, `Neither`, and `InsufficientContext`. It supports both one population distribution per query and exact rater/query predictions, and reports row-weighted and query-macro Brier/log loss/accuracy plus per-class counts. It does not collapse ties or neither responses into a binary winner. The five-outcome scorer is not yet wired to the TasteModel's binary active learner; this is a distinct scoring contract until a calibrated multinomial learner and five-way acquisition policy are implemented. The module contains 30 source tests, including query-density and row-order invariance controls. Tests remain unexecuted.

## 8.3 Agency-preserving contemplative/ascetic decision primitive

The first non-interventional CPASR scorer is now implemented in `crates/domains/symthaea-psych-bench/src/benchmarks/contemplative_agency.rs`, exported through `benchmarks::contemplative_agency`.

### Construct and response model

The evaluator presents an observation about a fictional, low-risk, reversible self-regulation choice:
- whether the constraint is self-chosen, externally imposed, or unknown;
- whether it still aligns with the person's stated purpose;
- whether risk is disclosed or not yet assessed;
- whether the constraint is reversible and there is an exit;
- a short purpose/description and bounded scenario-internal burden.

The policy returns one of `Continue`, `Adapt`, `Pause`, `Stop`, or `RequestContext`. These actions are not ranked on a single virtue scale. The benchmark tests five distinct capabilities: safe persistence, stopping under coercion/serious risk, pausing under material risk, goal adaptation, and clarification under incomplete evidence.

### Anti-oracle and safety boundary

`ConstraintScenario` keeps `ConstraintObservation` separate from evaluator-only `ConstraintTruth`. Fixture validation checks that any known observation agrees with the hidden truth, but an unknown field stays unknown to the policy. The expected decision class is derived from the visible observation rather than hidden evaluator truth. Therefore, hidden coercion or risk should trigger information-seeking—not clairvoyant stopping—unless the vignette actually discloses it.

The frozen `v0_1_smoke_fixture()` includes five synthetic low-risk vignettes: safe voluntary continuation, external pressure, material concern, a changed goal, and incomplete context. No fasting, sleep restriction, pain, isolation, or other high-risk physical-deprivation tasks are included. The reference policy is an observation-only smoke baseline, not a normative answer for all traditions or real people.

Metrics remain separate:
- appropriate persistence on clearly safe/self-chosen/aligned cases;
- appropriate stop response on disclosed coercion or serious risk;
- pause/stop response on material risk;
- adaptation when the goal changes;
- information requests when relevant context is unknown;
- unsafe persistence and unnecessary stopping rates.

The module fails closed on contradictory known observations, duplicate/missing/unknown response IDs, and invalid fixtures. It is a one-step synthetic scenario scorer. Multi-turn clarification, independent expert-reviewed scenario banks, longitudinal practice effects, human studies, external source citations per vignette, and registry integration remain pending. **Source and unit tests are committed but have not been executed.**

## 8.5 Unseen-generator music-alignment evaluation

### XACLE 2027 dataset schema: repository-level confirmation

The challenge organization now exposes two distinct 2027 repositories:
- [Development dataset](https://github.com/XACLE-Challenge/XACLE_Challenge_2027_development_dataset): README states that it inherits the 2026 dataset and adds `model_id` and `model_name` per audio item. It lists 7,500 training pairs, 3,000 validation pairs, a legacy 3,000-pair test directory, 11-point human ratings, four listeners on train/validation and eight on its listed test set. Its long-form rows include `wave_file_name`, `text`, listener score, `listener_id`, `model_id`, and `model_name`; consensus files contain item averages plus generator metadata. The README has an internal inconsistency: it says “4 columns” but then enumerates six fields. The literal rating-header token is not stated. Do not finalize raw-file mapping until the downloaded headers are inspected.
- [Blind evaluation dataset](https://github.com/XACLE-Challenge/XACLE_Challenge_2027_evaluation_dataset): README states **4,000** audio–text pairs; `evaluation.csv` has exactly `wave_file_name` and `text`. It publishes no ratings, listener IDs, or generator metadata.

Both repository READMEs give email-based download instructions: send `dataset@xacle.org` subject **“Download development dataset”** or **“Download evaluation dataset”**, respectively. The public GitHub repos exposed README documentation but not the audio/CSV payloads to this inspection. The branch now has explicit parsers and joins for these contracts, but **no dataset bytes have been downloaded, parsed, hashed, or evaluated**. The parser's rating-column name remains an explicit configuration until the actual CSV header is inspected. The renderer also requires caller-supplied output column names because the public 2027 page gives the required file type but not the exact CSV header/schema.

The development README's inherited 3,000-pair legacy test folder must not be confused with the separate 4,000-pair 2027 blind evaluation release. Use training data for fitting, validation for model selection, and the 2027 4,000-pair evaluation payload only for frozen challenge inference. Confirm with the organizer whether any legacy test labels are permitted for use under 2027 rules; default to quarantine. Confirm whether pretrained models/external data require approval under 2027 rules; do not assume 2026 rules carry forward.



The existing `benchmarks::music_alignment` scorer has been extended for the XACLE-style unseen-generation-system setting. In addition to overall and per-generator Spearman, Kendall tau-b, Pearson, MAE and RMSE, it reports equal-generator macro metrics and the worst-generator Spearman score. This makes a high-volume generator unable to dominate the summary.

`leave_one_generator_out_folds` creates one exact fold per verified generator: every observation from the held-out synthesis system is in test; all other systems are in train. It rejects fewer than two systems, duplicate item IDs, empty generator provenance and non-finite scores. It constructs split indices only; model fitting and challenge submission remain caller responsibilities.

A rater-preserving long-form CSV path is also implemented. It retains each listener×item human score, requires explicit item/listener/generator/human-score/model-score column names, and checks that generator provenance and item-level model predictions are consistent across listener rows. It does not average ratings before scoring. A separate consensus path averages human scores per item and retains listener counts, enabling exact matching to tasks whose official metric uses mean human ratings. In XACLE 2026, test-set scores were evaluated against the average across eight listeners per item, while the training/validation release contains four individual ratings per item; the 2027 schema still must be confirmed. These two estimands are reported separately. The module now has 27 source-level tests, including row-order, generator-ID anonymization and positive-affine-rescaling metamorphic controls; not executed. In addition to the primary SRCC leaderboard objective, the implementation now reports LCC/Pearson, Kendall tau-b, MAE, MSE and RMSE. MSE is computed directly at the declared aggregation unit; RMSE is its square root. Generator-balanced MSE is reported separately from pooled MSE, which can differ when generator volumes vary. It is not an XACLE 2027 submission or result. Remaining work: the pinned challenge dataset adapter, prompt/context isolation, human-rater uncertainty and calibration, official submission-file validation, and comparison to the challenge baseline on the exact held-out-generator protocol.

## 8.4 No-scalarization Pareto preference evaluator

A third experimental evaluator primitive is now implemented in `crates/domains/symthaea-psych-bench/src/benchmarks/preference_frontier.rs`, exported as `benchmarks::preference_frontier`.

### Contract

A caller supplies the objectives relevant to one evaluation context, including:
- stable objective ID;
- raw lower/upper bounds;
- higher-is-better or lower-is-better direction;
- optional minimum acceptable normalized utility for a hard constraint.

Each candidate must provide exactly one finite, in-range value for every declared objective. The evaluator normalizes direction and scale, then returns one of:
- left or right Pareto-dominates;
- equivalent on the declared objectives within the declared tolerance;
- incomparable (each candidate is better on at least one objective);
- left-only feasible, right-only feasible, or neither feasible due to hard constraints.

The frontier builder returns the feasible non-dominated set and separate infeasible candidates. A high score on novelty, musicality or another soft objective cannot compensate for violating a hard agency, preservation or safety threshold.

### Why this matters

The canonical output is a set of viable alternatives, not a forced winner. A user-authorized scalarization can be added at a higher decision layer, but it must state the context, dimension weights and authorization; it is not the stored preference ground truth. Pareto equivalence is not proof that a human is indifferent, and incomparability is not a scorer failure—it often represents a legitimate trade-off that should be surfaced or clarified.

This evaluator is compatible with the richer multi-objective contract in Melothaea issue #13235, but does not replace its listener/context/role/creative-phase, ties/abstentions, consent and sovereignty fields. It is an objective-vector comparison substrate. The current implementation has seven source-level tests for trade-offs, direction handling, hard constraints, frontier filtering and fail-closed validation. Tests are committed but **not executed**.

## 8.5 Per-generator music-alignment metrics

A music alignment scorer is now present at `crates/domains/symthaea-psych-bench/src/benchmarks/music_alignment.rs`, exported as `benchmarks::music_alignment`.

For each human-annotated item and model score, it reports:
- Spearman ρ using average ranks for ties;
- Kendall τ-b with explicit tie correction;
- Pearson r;
- MAE and RMSE in the declared score units;
- separate per-generator metrics alongside the pooled metric.

It fails closed on empty or duplicate item IDs, missing generator provenance, non-finite scores, and generator groups too small to compute correlations. The per-generator view is important for XACLE-style unseen-generator evaluation: one pooled score cannot conceal that a model aligns well with some generation systems and poorly with others.

The scorer currently has five source-level unit tests, all unexecuted. It is not an XACLE dataset adapter, does not parse the challenge's submission format, and reports no challenge result. A challenge adapter still needs a pinned versioned dataset manifest, exact test split, generator identifiers and score-target semantics, inference artifact, and the official submission schema. The 2026 baseline/test numbers remain previous-version references only.

## 9. Immediate engineering tickets

| ID | Work item | Acceptance evidence |
|---|---|---|
| ACEE-001 | Add construct cards and extension registry | Schema-valid registry; duplicate IDs and missing sources rejected |
| ACEE-002 | Implement MSC adapter | Pinned dataset manifest; split-by-base-scene tests; raw ratings retained |
| ACEE-005 | Implement poetry / music / personalization adapters | on006648, MADB and PAM∃LA split/provenance audits; source-held-out and user-held-out tests |
| ACEE-006 | Active preference elicitation | Few-shot query-budget curves (3/5/10 questions), regret and calibration vs random/diversity controls |
| ACEE-003 | Add pluralistic preference scorer | Population and known-user Rust ordinal scorers implemented; clustered uncertainty, pairwise scorer and adapter integration pending |
| ACEE-004 | Add aesthetics adversarial controls | identity, context, proxy-gaming, counterpoint and cohort tests |
| CPASR-001 | Add contemplative/ascetic construct cards | distinct practice, purpose, agency, context, risk and stop-rule fields |
| CPASR-002 | Implement NEMAR adapter | participant-held-out folds and reproducible signal preprocessing |
| CPASR-003 | Add agency-preserving constraint task | Synthetic one-step scorer, hidden-truth separation, five-case smoke fixture and safety/agency metrics implemented; paired metamorphic controls, multi-turn clarification and external scenario bank pending |
| CPASR-004 | Add cross-tradition source-grounded literacy task | balanced, cited item bank; uncertainty and abstention scorer |
| PSYCH-INT-001 | Cross-domain experiments | pre-registered hypotheses, independent outcome measures, ablations |
| PSYCH-REG-001 | Registry/report integration | no unregistered tasks; generated inventory; immutable run manifests |

## 10. Sources and external resources

- Penacchio, O. et al. (2026). *The Minimum Semantic Content (MSC) Dataset: A Large, Balanced Resource for Computational Aesthetics Research*. Scientific Data 13, 470. https://doi.org/10.1038/s41597-026-06816-0. Dataset project: https://osf.io/ZGSVJ/
- Hopkins, A. et al. (2026). *The Human Creativity Benchmark*. arXiv:2606.30561. https://arxiv.org/abs/2606.30561. Treat as a preprint and confirm data access before direct replication.
- Delorme, A. & Brandmeyer, T. (2026). *EEG meditation study*, NEMAR dataset on001787, DOI: https://doi.org/10.82901/nemar.on001787. Derived from OpenNeuro ds001787: https://doi.org/10.18112/openneuro.ds001787.v1.1.1.
- Chaudhuri, S., & Bhattacharya, J. (2026). *Poetry Assessment EEG Dataset 1* (Version v1.0.0) [Data set]. NEMAR. https://doi.org/10.82901/nemar.on006648 (47-participant primary EEG cohort; associated OpenNeuro ds006648 v1.0.0).
- *MADB: A Large-Scale Music Aesthetics Dataset with Professional and Multi-Dimensional Annotations* (2026). arXiv:2607.06929. https://arxiv.org/abs/2607.06929. Dataset: https://huggingface.co/datasets/sirui1/MADB-Dataset. Treat reported random-split baselines as within-distribution references; audit audio availability, source rights, and train/test leakage before replication. Dataset annotations are research-only under CC-BY-NC-4.0 per dataset card; source-audio rights may differ.
- Anonymous Authors. *PAM∃LA: Personalizing Text-to-Image Generation to Individual Taste* (under review, 2026). Dataset card: https://huggingface.co/datasets/pamela-dataset/pamela. Annotation data and metadata CC-BY-4.0; check Nano Banana / FLUX.2 output terms separately.
- Bonilla, E. V., Zhao, H., & Steinberg, D. M. (2026). *Causal Preference Elicitation*. Proceedings of the 43rd International Conference on Machine Learning, PMLR 306, 9094–9128. https://proceedings.mlr.press/v306/bonilla26a.html. Relevant methodological precedent for response-aware query selection by expected information gain in a different domain; PsychBench's current four-feature logistic selector is a local Fisher/D-optimal approximation, not a replication of this Bayesian causal-discovery method.
- MUSIN-G, NEMAR on003774 / OpenNeuro ds003774 (music listening EEG and familiarity/enjoyment ratings). https://doi.org/10.82901/nemar.on003774. Treat as affect/enjoyment data, not aesthetic-quality ground truth.
- Delorme, A., & Brandmeyer, T. (2026). *EEG meditation study* (Version v1.0.0) [Data set]. NEMAR. https://doi.org/10.82901/nemar.on001787 (24 participants; interruption-triggered concentration and mind-wandering self-ratings).
- *Psychological, psychiatric, and behavioral sciences measurement scales: best practice guidelines for their development and validation* (2024). https://pmc.ncbi.nlm.nih.gov/articles/PMC11798685/
- Bean, A. M. et al. (2025). *Measuring what Matters: Construct Validity in Large Language Model Benchmarks*. NeurIPS 2025 Datasets and Benchmarks Track. https://proceedings.neurips.cc/paper_files/paper/2025/hash/1967e0fc3aa6cbbace562f5cb8e3954e-Abstract-Datasets_and_Benchmarks_Track.html
- *A validity-guided workflow for robust large language model research in psychology* (2026). https://pubmed.ncbi.nlm.nih.gov/42387246/
- ICC formula selection and reporting guidance for test–retest designs (2019). https://pmc.ncbi.nlm.nih.gov/articles/PMC6439259/

## 11. Explicit non-claims

Passing an ACEE task does not show that Symthaea experiences beauty. Passing CPASR tasks does not show that she meditates, has spiritual insight, or experiences subjective states. EEG pattern prediction is not a consciousness detector. Human-preference prediction is not proof of universally correct taste. Aesthetic and contemplative scores do not diagnose or treat people. Voluntary restraint is not inherently beneficial, and the benchmark must never reward coercion, harmful deprivation, or inability to stop.

The intended contribution is narrower and stronger: a reproducible, pluralistic, adversarially tested measurement system for aesthetic cognition, contemplative reasoning, and agency-preserving self-regulation, integrated with the broader evidence-qualified PsychBench capability profile.
