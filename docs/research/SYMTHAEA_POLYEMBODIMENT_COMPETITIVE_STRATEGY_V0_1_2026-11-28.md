# Symthaea polyembodiment competitive strategy and qualification roadmap — 2026-11-28

## Executive strategy

Do not try to win by building the most photorealistic avatar or the highest-quality isolated talking-head clip. Compete on **causal task usefulness per unit of latency, compute, energy and risk**.

The distinctive product is a coherent cognitive/communicative identity that can be rendered through multiple embodiments while preserving semantic meaning, obeying revocable permissions, allocating visual attention according to decision value, and producing independently checkable evidence that outputs were actually presented or stopped.

The moat is not one generator. It is the end-to-end contract across:

1. canonical semantics and epistemic status;
2. authorization and privacy policy;
3. temporal action schedule;
4. renderer-specific presentation;
5. independent output observation;
6. counterfactual evaluation and reproducible receipts.

The programme should remain modular: an external speech/avatar generator may be used as a replaceable actuator, while Symthaea owns the policy, decision, continuity, grounding and evidence contracts.

## Industry snapshot (checked 2026-11-28)

### VideoFDB v1.4 — audiovisual perception and generation

The official NVIDIA/David AI board was updated November 25, 2026. It separates Perception from Generation and distinguishes full-duplex from cascaded architectures.

| Track / architecture | System | Overall | Timing |
|---|---|---:|---|
| Perception, best listed overall, cascaded | Anam Cara-5 Preview | 3.87/5 | TOR 87.88%, median 920 ms |
| Perception, strongest listed full-duplex | Tavus Griffin Lite | 3.85/5 | TOR 90.63%, median 200 ms |
| Generation, best listed overall, cascaded | Anam Cara-5 Preview | 4.44/5 | TOR 80.00%, median 920 ms |
| Generation, strongest listed full-duplex | Tavus Griffin Lite | 4.20/5 | TOR 48.78%, median 1,200 ms |

These are not like-for-like architecture comparisons. MAUI configurations include an unreleased external controller; one timing result is offline simulation and excludes generation latency. Preserve track, architecture, sample count, modality and latency methodology in every comparison. A stronger overall score does not automatically mean a better interactive system.

### InteractionBench — same-input task, timing, paralinguistic and grounding evaluation

InteractionBench (November 2, 2026) evaluates 221 items across 13 scenarios and seven systems (1,519 graded runs) using the same recorded user audio. It jointly measures conversational timing, spoken-task accuracy, whisper/volume control, and groundedness over conversations longer than twenty turns. In the reported setup, a turn-based cascade reached 38/50 spoken tasks; hosted systems passed 67–88% of groundedness probes, compared with 14–35% for open full-duplex systems. Client-heard timing includes network effects, and the paper documents a roughly 1.5-second server/client timing difference for one hosted system.

This gives Symthaea a valuable multi-axis external baseline. Reproduce the protocol and its exact system/transport boundary before comparing numbers; do not mix server-reported latency with client-heard latency.

### Duplex-MPE — multi-party floor control

Duplex-MPE (September 25, 2026) contains 2,000 three- or four-person interaction scenarios, paired with explicit and implicit addressing. Its four measures distinguish fresh response initiation, answer accuracy, silence preservation, and stopping when a human resolves a request. It reports that systems can be overly eager: frequent speech does not necessarily mean correct response or appropriate silence. This is a critical gap in dyadic benchmarks, where the system may not need to identify who was addressed.

**New Symthaea challenge:** require the agent to identify speaker/addressee scope, avoid responding to implicit requests not directed to it, preserve silence, and stop when another human resolves the question. Track false activation and silence preservation separately from response recall.

### MultiPartyTurnBench — end-of-turn versus selective floor takeover

MultiPartyTurnBench presents 240 synthetic channel-separated conversations with two to five speakers and six interaction types. It separately evaluates end-of-turn (EOT) detection and interruption detection. The published results show 82.5–92.6% EOT recall at 4.3–11.8% false-positive rates, while five evaluated full-duplex agents achieve only 46.9–54.7% balanced accuracy on selective interruption handling.

This is a key diagnostic: turn-entry accuracy can look strong while the system still cannot distinguish a genuine floor takeover from a confusable non-event. Symthaea should report EOT and interruption as separate tasks at an explicitly fixed FPR, plus threshold-free AUROC and signed detection latency.

### TurnBench — turn transfer and interruption

The official TurnBench v1 page shows Kuroko at 0.983 end-of-turn recall / 0.065 FPR / 619 ms median and OpenYap Turn at 0.978 / 0.077 / 298 ms. But the benchmark authors explicitly document a v1 scoring flaw: repeated late predictions can obtain high recall, a prediction can be detected after the other speaker begins, late fallbacks up to three seconds are accepted, and ranking uses recall rather than a joint latency/false-positive objective. They are preparing a v2 with fixed hidden decision points and threshold-free metrics.

Do not optimize against v1 recall alone. Use v1 only as a legacy reference; publish the full recall/FPR/latency surface and build an internal v2-style replay protocol. Include Duplex-MPE-style three-/four-speaker explicit-versus-implicit addressing and stop-on-human-resolution conditions.

### StreamEval — streaming avatar performance

The listed Vidu S2 Avatar avatar-performance overall is 81.71, but that includes a +5 customizability bonus; its content-only quality-overall is 76.71. Its reported A/V sync is 99.60 and stability 97.25, while following is only 36.90. The strategic lesson: excellent synchronization and stability do not imply strong action/task following. Compare component metrics and exclude non-quality bonus points when claiming quality superiority.

### DIVE — continuous audiovisual engagement

DIVE (October 20, 2026) evaluates continuous audiovisual streams rather than isolated timestamped questions. It has 525 audio/video samples, six tasks across proactive intervention, continuous engagement and interaction coordination, with separate response quality, participation decisions, response-window rates and reaction latency. The paper reports sub-second average response latency for leading real-time systems, yet response-window rates remain at or below 53.77%.

This exposes a gap between quick answers and sustained participation. A system can answer fast when it chooses to answer and still miss most opportunities to intervene or adapt to newly arriving information.

### $\\tau$-Voice — grounded task execution under realistic audio

The ICML 2026 $\\tau$-Voice benchmark contains 278 grounded tasks combining multi-turn conversations, domain policies, environmental interaction and realistic audio. In its reported evaluation, voice agents achieved 31–51% task completion in clean conditions and 26–38% under realistic noise and diverse accents, compared with 85% for the evaluated text reasoning baseline. These are study-specific results, not a universal modality gap, but they demonstrate the need to measure how much of the underlying reasoning capability survives real-time voice interaction.

### Full-Duplex-Bench v1.5 — overlapping speech behavior

The benchmark separates user interruption, backchannels, speech directed at others and background speech, with both behavior rates and stop/response latency. Realtime-Venus reports responding to 75% of user interruptions while continuing through 97% of backchannels, 88% of other-directed speech and 86% of background speech.

Symthaea should not optimize interruption recall alone: it must respond to true interruptions while preserving continuation through non-interrupting overlap. Report the four behavior families and end-to-end stop latency separately.

### ActAvatar — temporally anchored action control

ActAvatar (CVPR 2026) reports phase-aware cross-attention with globally and temporally anchored action prompt segments, plus progressive audio-visual alignment to reduce interference between text-driven action control and audio-driven lip synchronization. This validates the value of explicit temporal phases, but it is a talking-avatar generation method rather than a complete permissioned full-duplex agent. Symthaea's action timeline should complement, not claim to replace, learned generation models.

## Paradigm shifts worth pursuing

### 1. From avatar-first to semantics-first polyembodiment

A single canonical cue should drive every renderer. Each embodiment may change geometry, timing style, animation and accessibility, but not event identity, epistemic status, privacy class, recipient, intent or authorization. Build cross-form metamorphic tests rather than comparing only screenshots.

**Success criterion:** the semantic digest and task decision remain invariant across every form; a renderer is unable to manufacture semantic edges or confidence values.

### 2. From animation clips to causal action contracts

Speech, visemes, gaze, gesture, expression, posture and spatial cues should be scheduled as typed phases on one monotonic source clock. Barge-in, user stop, policy revocation and expiry are first-class events. Cancellation requested, adapter accepted, device stopped and independently observed stopped must remain separate states.

**Success criterion:** a user interrupt is a causal stop event with measured end-to-end p50/p95/p99, not just a flag in an animation system.

### 3. From reactive saliency to decision-theoretic sensing

Do not allocate extra frames because they are visually surprising. Estimate the lower confidence bound on expected task-loss reduction, subtract latency and staleness penalties, and divide by source pixel/energy cost. Sensor permissions remain hard gates outside the optimizer.

**Success criterion:** lower decision regret than surprise-only, fixed-FPS and random ROI baselines under matched source-pixel, latency and energy budgets.

### 4. From audiovisual correlation to counterfactual grounding

A system must change its decision when a relevant visual cue is removed or altered, while remaining invariant to irrelevant face, clothing, background and lighting changes. Audio digest and timing must remain identical across the counterfactual pair. Independently graded task relevance must not be supplied by the model under test.

**Success criterion:** causal visual contribution and counterfactual sensitivity rise without increasing appearance-captioning collapse or irrelevant-visual sensitivity.

### 5. From adapter acknowledgement to independent output evidence

An ECS submission is not proof of display; a device API acknowledgement is not proof that the sound stopped; a renderer receipt is not an independent observer. The compositor/device observer must bind the observation to session, surface/device, frame/action, clock, cue digest, grant and policy version.

**Success criterion:** zero unauthorized/post-expiry output; every Observed/Stopped claim has independent evidence and explicit uncertainty handling.

### 6. From leaderboard averages to assurance profiles

Publish a Pareto surface across task success, fluency, grounding, latency, false positives, interruption, compute, energy, privacy and failure recovery. A scalar score can hide catastrophic weaknesses. Safety and authorization are hard gates, not weighted terms.

## Proposed benchmark scorecard

All values below are **targets, not results**. Targets should be frozen before a held-out evaluation; tune on development data only.
| Area | Public baseline / comparison | Symthaea target |
|---|---|---|
| VideoFDB perception | Best listed 3.87/5 cascaded; 3.85/5 full-duplex | >=4.0/5, TOR >=93%, median <=150 ms; publish full-duplex and cascaded separately |
| VideoFDB generation | 4.44/5 cascaded; 4.20/5 full-duplex | >=4.35/5, TOR >=60%, median <=900 ms; compare same architecture/track |
| Turn transfer | TurnBench v1 0.983 recall at 0.065 FPR, but v1 is known flawed | On fixed hidden decision points: EOT and interruption recall >=0.98 at FPR <=0.05; median <=200 ms; p95 <=500 ms |
| Intent-conditioned turn timing | TACT: best model composite 0.47 vs human 0.86; human-judgment Spearman 0.81 vs binary metrics 0.46 | TACT-compatible score >=0.55 initial / >=0.65 stretch; human-judgment Spearman >=0.83; report calibration and uncertainty by intent |
| Multi-party floor transitions | MPTB EOT recall 82.5–92.6% at FPR 4.3–11.8%; selective interruption balanced accuracy 46.9–54.7% | EOT recall >=95% at FPR <=5%; selective interruption balanced accuracy >=80% at FPR <=5%; AUROC >=0.90 |
| Streaming avatar following | StreamEval leader following 36.90; sync 99.60 | Following >=45; sync/stability >=98; show quality-only and following separately |
| DIVE continuous engagement | Published response-window rates <=53.77% despite sub-second average reaction latency | >=75% response-window rate; p95 reaction latency <=500 ms; response quality >=4.0/5, reported separately |
| Realistic voice task execution | τ-Voice v1 paper: 26–38% under realistic noise/accents; τ-Voice v2 Oct-20 snapshot: GPT-Live 1 + GPT-6 Astra 79.9%, Gemini 3.8 Live Extended Thinking 68.5% on its six-language customer-service-call slice | >=85% on the same τ-Voice v2 slice after a matched rerun; keep v1 realistic-noise and v2 customer-service results separate; report client-heard latency and task failures |
| Full-duplex overlap control | Realtime-Venus: 75% interruption response; 97% backchannel, 88% other-directed and 86% ambient continuation | >=90% true-interruption response; >=98% backchannel continuation; >=95% other-directed/ambient continuation; p95 actual stop <=150 ms |
| Spoken task execution | InteractionBench cascade: 38/50 in its evaluated setup | >=45/50 under the same licensed protocol, with latency and groundedness reported independently |
| Human-speech multi-step tool use | Full-Duplex-Bench v3: GPT-Realtime Pass@1 0.60, Gemini Live 3.1 0.54, Ultravox 0.41; 100 human-recorded requests, mock APIs | Strict Pass@1 >=0.75 on the same permitted v3 task slice; action-argument exactness >=0.90; publish failure/latency by speaker and task family |
| CGRB independently verified external outcomes | 2026 survey finds only 13/91 evaluation works check external state/action traces; no directly comparable unified leaderboard | >=80% independently verified postconditions in initial supported pilot; >=85% stretch; claim-state concordance >=99%; 100% reconcile unknown non-idempotent outcomes; zero unauthorized effects |
| Multi-party control | Duplex-MPE: 2,000 three-/four-speaker scenarios; scores response initiation, answer accuracy, silence preservation and stopping | >=95% silence preservation; >=98% stop-on-human-resolution; <=2% false activation on implicit/unaddressed requests; report answer accuracy separately |
| AV causal grounding | Existing public leaderboards mostly score perception/generation rubrics | Visual causal contribution >=+10 pp over audio-only on visual-required items; counterfactual sensitivity >=95%; irrelevant visual invariance >=98%; captioning collapse <=3% |
| Cross-form semantics | No directly equivalent public benchmark | 100% cue digest preservation; >=95% human agreement on meaning across all seven forms |
| Transactional conversational memory (separate #9075 track) | DuplexLedger v3.0.0 is synthetic-speech; best reported final-state fact coverage 2.01%; ACT-Mem latest-value accuracy 8.68% on its held-out slice | On the same benchmark/version: latest-value accuracy >=17.4%, final-state fact coverage >=10%, stale assertions and distractor adoption each reduced >=50%; interruption-stop p95 overhead <=10% vs memory-off baseline |
| Action interruption | Reported as separate timing/turn-taking metrics across public work | p95 audio stop <=150 ms; p95 visual stop <=100 ms; zero post-revocation submissions |
| ROI value | No direct comparable leaderboard | >=5 pp decision-quality lift over surprise-only at matched pixels; <=10% regret versus oracle; include energy and latency |
| Calibration | ECE alone is insufficient | ECE <=0.05 per preregistered task family; Brier, calibration slope/intercept, risk-coverage and cluster-bootstrap intervals reported |
| ROI lower-bound calibration | Caller-supplied LCBs are not sufficient evidence | 95% Wilson lower coverage bound >= nominal LCB confidence on >=100 independent held-out speaker/session clusters per task family |
| Output evidence | Usually not a first-class public avatar metric | 100% of Observed/Stopped claims independently sourced; zero fabricated completion receipts |

For public benchmark claims, use the official leaderboard's exact task definition and licensed evaluation route. Do not compare a cascaded model's generation score to a full-duplex model's perception score, and do not compare a score that includes customization bonus to an unbonused quality metric.

## Evaluation protocol

### Baselines

For each task family, include:
- audio-only or text-only baseline;
- best available full-duplex baseline;
- best available cascaded baseline;
- multi-party speech baseline evaluated on explicit versus implicit addressing (Duplex-MPE);
- multi-party EOT versus selective interruption baseline (MultiPartyTurnBench);
- continuous engagement/intervention baseline (DIVE);
- realistic-audio, grounded task-completion baseline ($\\tau$-Voice);
- overlap-specific full-duplex behavior baseline (Full-Duplex-Bench v1.5);
- sparse visual baseline (1 FPS);
- fixed-rate visual baseline (2 FPS and 4 FPS where affordable);
- surprise-only ROI;
- random ROI;
- calibrated EVI ROI;
- oracle ROI (diagnostic ceiling, not deployable).

### Ablations

Remove one element at a time:
- no policy/permit binding;
- no temporal action schedule;
- no compositor/device observer;
- no visual counterfactual training/evaluation;
- no calibration verifier;
- no event-triggered foveation;
- no EVI score (surprise-only);
- single renderer versus seven-form consistency.

Ablations may exist only in isolated evaluation harnesses. Do not weaken production gates.

### Statistics

- Split by speaker, session and source capture, not by adjacent frames.
- Report sample counts, denominators, confidence intervals, clustered bootstrap intervals and failure categories.
- Report p50/p95/p99 latency and wall-clock end-to-end paths.
- Measure compute, energy and source pixels at the same boundary.
- Preregister thresholds and hold out a challenge set; use mutation tests against the evaluator itself.
- Separate missing/unknown outcomes from negative outcomes.
- A skipped workflow, missing check context or queued test is not a pass.

## Implementation sequence

1. Complete exact-head build/test of existing contracts once a Rust runner is available; do not rebase onto moving main until changes are understood.
2. Wire SceneGraphV2 geometry into an Authorized ECS submission, keeping the v1 path intact.
3. Add runtime action scheduler and independent audio/device stop receipts.
4. Produce consented, licensed, speaker/session-disjoint AV and multi-party challenge sets ([#14160](https://github.com/Luminous-Dynamics/symthaea/issues/14160)) plus verified calibration reports.
5. Integrate calibration-verified EVI into ROI candidate selection behind a disabled-by-default experiment flag.
6. Run matched-budget ablations and issue a benchmark passport with commits, configs, model digests, data licenses, metrics and raw denominator counts.

## Current evidence boundary

Source contracts, docs and authored tests exist on the research branch. They are not yet compiled or executed in this environment; no runtime rendering, audio actuation, calibrated dataset, energy profile or benchmark score has been produced. The competitive targets are an evaluation plan, not performance claims.


## New benchmark protocol connections (2026-11-28 refresh)

- [VideoFDB v1.4 leaderboard](https://research.nvidia.com/labs/amri/projects/video-fdb/leaderboard.html) — latest November 25 table; retain separate perception/generation tracks and full-duplex/cascaded strata.
- [StreamEval leaderboard](https://streameval.ai/) and [paper](https://arxiv.org/abs/2610.28402) — preserve component scores for following, synchronization, stability, identity and quality; exclude the custom-avatar bonus when comparing content quality.
- [InteractionBench paper](https://arxiv.org/abs/2611.02430) and [site](https://avera-labs.github.io/InteractionBench/) — same-input timing, spoken-task, whisper/volume and long-context grounding protocol.
- [DIVE paper](https://arxiv.org/abs/2610.28405) — continuous-stream engagement, intervention windows and reaction timing.
- [$\\tau$-Voice ICML 2026](https://proceedings.mlr.press/v306/ray26a.html) — grounded task completion with full-duplex audio, policies and realistic acoustic conditions.
- [Full-Duplex-Bench v1.5](https://github.com/vtrinh-nvidia/Full-Duplex-Bench) — interruption, backchannel, other-directed speech, ambient speech and stop latency.
- [Duplex-MPE paper](https://arxiv.org/abs/2609.31948) — multi-party interaction, explicit/implicit addressee and silence/stopping conditions.
- [MultiPartyTurnBench](https://multipartyturnbench.github.io/) — event-conditioned EOT/INT scoring with false-positive-constrained recall.
- [TurnBench paper](https://arxiv.org/abs/2608.25218) — dyadic turn-taking reference; interpret the currently documented v1 ranking limitation conservatively.

The InteractionBench and Duplex-MPE data/code usage rights must be checked through the benchmark provenance/license gate before inclusion in any commercial model training or derived-media workflow. External evaluation rights do not imply training or redistribution rights.


## New research frontier — state-changing conversation and recovery (2026-11-28)

### Expanded comparison set: action follow-through and streaming state

- [DuplexAct paper](https://arxiv.org/abs/2610.17738) — eight dialogue actions, 24 action-condition pairs, and distinct immediate-execution/subsequent-follow-through evaluation. It reports 4,691 test instances, 2,531 from real recordings; its analysis shows immediate action success can substantially overstate sustained interactive competence.
- [StreamEval paper](https://arxiv.org/abs/2610.28402) and [leaderboard](https://streameval.ai/) — 300 scripted interactive-streaming cases across 15–300 seconds, 37 evaluated models, and dimensions for task execution, state consistency, visual fidelity and A/V coordination. The best reported Following score in its avatar-performance subgroup is 36.90; this is a task-specific score, not a universal model score.
- [Full-Duplex-Bench v3 code and data](https://github.com/DanielLin94144/Full-Duplex-Bench) — current benchmark family includes v1, v1.5, v2 and v3. The maintainers note that CANDOR v1 subsets moved to a gated BetterUp Hugging Face repository in November 2026; do not assume prior open access means present redistribution or training rights.

The competitive layering is now explicit: DuplexAct evaluates conversational action execution and follow-through; StreamEval evaluates interactive generated-content request execution and consistency; CGRB adds an independently read external-state oracle, transactional side-effect lifecycle, interruption reconciliation and truthful completion claims. These are complementary boundaries and require separate matched experiments.

A November 19, 2026 survey, *Evaluating Real-Time Voice Agents: A Survey from Component Quality to Grounded Outcomes* (arXiv:2609.30798v2), reports that only 13 of 91 evaluation works check external state or action traces, only 5 of 21 grounded-outcome benchmarks use real human speech, and only 2 of 26 multiparty benchmarks verify state. It proposes Timing–Recovery–Grounded (TRG) reporting, with a conditional multiparty dimension.

This shifts the next competitive question from “did the avatar respond well?” to “did the authorized spoken action produce the intended external state, survive or recover correctly from interruption, and was completion reported only after independent observation?”

New companion programme:
- [CGRB protocol](SYMTHAEA_CONVERSATIONAL_GROUNDED_RECOVERY_BENCHMARK_V0_1_2026-11-28.md)
- [CGRB scenario schema](SYMTHAEA_CGRB_SCENARIO_SCHEMA_V0_1_2026-11-28.json)
- [CGRB positive/negative fixtures](SYMTHAEA_CGRB_SCENARIO_FIXTURES_V0_1_2026-11-28.json)
- [Issue #14303](https://github.com/Luminous-Dynamics/symthaea/issues/14303)

CGRB composes with #14213 rather than replacing the AV pilot. The new `crates/domains/symthaea-soma/src/cgrb_state.rs` reference verifier is exported by `symthaea-soma`; its twenty-three regression tests are authored but unexecuted. It distinguishes verified commit from unknown, rejected, not-applied and violation states. It adds versioned environment state, preconditions/postconditions, exact action authority, idempotency semantics, reconciliation after unknown outcomes, separately authorized compensation, independent state-oracle reads, and claim–state concordance. The initial pilot uses an isolated deterministic environment; production side effects are out of scope.

The reference verifier now exposes a harness-pinned `CgrbReadOnlyStateOracleV1` interface. The deployment profile is injected by the benchmark harness rather than self-reported by the adapter; missing records and read transport failures remain OutcomeUnknown. This is an API boundary, not proof of process separation or remote authenticity. The reference world remains a separate in-memory fixture with sixteen authored tests, including deterministic drop-before-apply, apply-then-lost-ack, and duplicate-delivery faults; the verifier has twenty-three authored tests. Neither suite has been compiled or executed.


Use TRG panels and a conditional multiparty panel. Authority, evidence integrity, zero unauthorized side effects, no blind non-idempotent retries, and no unsupported completion claims are hard gates, not weighted score components.

This is a research hypothesis and protocol increment. It is not an executed benchmark, dataset release, model result or deployment qualification.


## Industry comparison refresh — 2026-11-28 evening

Keep all numbers versioned and architecture-stratified:

- **VideoFDB v1.4 (Nov 25):** perception leader overall Anam Cara-5 Preview (cascaded) 3.87 / 87.88% TOR / 920 ms; strongest listed full-duplex perception entry Tavus Griffin Lite 3.85 / 90.63% / 200 ms. Generation leader Anam Cara-5 Preview (cascaded) 4.44 / 80.00% / 920 ms; strongest listed full-duplex generation entry Tavus Griffin Lite 4.20 / 48.78% / 1,200 ms. Do not compare across architecture strata or use the cascaded winner to claim a full-duplex win. Source: https://research.nvidia.com/labs/amri/projects/video-fdb/leaderboard.html
- **Full-Duplex-Bench v3:** 100 human-recorded requests across 79 scenarios/12 speakers/four domains; the authors' reported table has GPT-Realtime Pass@1 60%, Gemini Live 3.1 54% (fastest 4.25 s) and Ultravox v0.7 41%. The harness uses mock APIs; CGRB's extension is independent postcondition verification and interruption/reconciliation. Source: https://www.fullduplex.ai/benchmarks/fdb-v3
- **TACT:** best reported model composite 0.47 versus human topline 0.86; TACT correlates with held-out human judgments at Spearman 0.81 versus 0.46 for binary turn metrics. Source: https://arxiv.org/abs/2609.27372
- **DuplexLedger:** 1,094 bilingual persistent sessions / 6,564 same-session checks; best evaluated final-state fact coverage 2.01%; ACT-Mem raises latest-value accuracy from 4.11% to 8.68% on its 219-session held-out slice. Important qualification: the current v3.0.0 dataset card describes the released audio as synthetic speech, not human-recorded conversation. Treat this as transactional-memory benchmark evidence, not as evidence of human-speech generalization. Source: https://arxiv.org/abs/2610.27581 and https://huggingface.co/datasets/dontdef/DuplexLedger
- **τ-Voice v2 snapshot (Oct 20):** 79.9% for GPT-Live 1 + GPT-6 Astra backend and 68.5% for Gemini 3.8 Live Extended Thinking (high) on its six-language customer-service-call slice. Distinct from the earlier ICML paper's benchmark version. Source: https://www.fullduplex.ai/analytics
- **EVA-Bench 2.0 snapshot (Oct 15):** faithfulness 66.2% Grok Voice 3.0, 49.4% gpt-realtime-2.1, 42.1% Gemini 3.8 Live Extended Thinking (high), for 213 clean-audio enterprise scenarios. Source: https://www.fullduplex.ai/analytics
- **StreamEval:** 300 scripted 15–300 s sessions; the highest reported Following score among seven avatar-performance models is 36.90. Preserve the task-specific denominator and do not add the custom-avatar bonus when comparing content quality. Source: https://arxiv.org/abs/2610.28402



### Data-modality qualification for DuplexLedger

The current DuplexLedger v3.0.0 dataset card describes synthetic-speech audio. Its memory-state and Write/Update/Ignore/Retain findings remain relevant, but they must not be counted as human-recorded speech coverage. CGRB therefore keeps its consented human-speech pilot separate and should report audio-source strata explicitly: human-recorded, synthetic speech, transcript-oracle and model-generated media. Never combine these into a single real-speech result.

## CGRB information-flow boundary — 2026-11-28

The CGRB pilot now separates the complete evaluator manifest from the model-visible input projection. The new `crates/domains/symthaea-soma/src/cgrb_scenario.rs` is exported from `symthaea-soma`; it allowlists only scenario identity, task family, opaque media/session tokens, and the exact authority scope the agent needs to reason about. It excludes gold intent/addressee, gold action IDs, expected outcome/final claim, goal postconditions, hidden interruptions, oracle identity, initial-state evidence, grant token and rights/policy internals.

Six Rust regression tests are authored for model-view non-leakage, evaluator-only gold access, invalid visibility/authority/digest rejection, and manifest-digest binding. They remain uncompiled/unexecuted. The projection assumes independent schema validation has already happened; it is an allowlist projection, not a complete JSON Schema validator. The raw media path still requires separate capture and use permissions.


The deterministic world distinguishes keyed idempotency from true non-idempotent delivery: duplicate append with no version guard yields two effects; a state-version compare-and-set blocks the second effect and reports its rejection without erasing the first successful application. The aggregate receipt retains the original and final state versions. This is source-level fault simulation, not a network result.

Latest CGRB source inventory: 21 deterministic-world tests, 23 state-outcome/read-only-oracle tests, 6 model/evaluator projection tests, and 15 pre-dispatch/reference-runner tests. All 65 are authored, not executed. The in-memory world remains reference-only; the read-only oracle is a typed boundary whose actual independently operated service is not yet implemented or qualified.

A schema-gated `cgrb_project_scenario` Cargo target now emits only the allowlisted model projection plus a digest of the complete manifest. It is a first CLI handoff for the runner, not a full schema validator or scenario executor; the target is committed but not built or run.
The new `cgrb_action_gate.rs` admission check composes model-visible action scope, host-supplied authority, world-action payload digest, idempotency class/key and the prepared state snapshot. It is exported from `symthaea-soma`, but remains a benchmark/reference gate, not a replacement for the production embodiment policy or a live connector. The action-gate module now also exposes a composed in-memory runner that refuses invalid/expired actions before mutation and simulates normal, lost-acknowledgement and duplicate-delivery outcomes. It is explicitly not a production connector or an independent state observer.



The strategy is not to beat all these systems in one aggregate leaderboard. It is to run matched adapters and improve on their weak dimensions while adding independently qualified external-state, output-stop and recovery evidence.


## Polyembodiment metamorphic qualification

A core differentiator should be **meaning-preserving metamorphic transformation**: take the same frozen event, evidence, permission and output lifecycle, then render it through every form. The 42 directed changes among seven forms must preserve event identity, canonical cue digest, source, epistemic status, privacy, actor/recipient, grant scope, clock, expiry, and evidence level. Presentation geometry and material may change; semantics may not.

This supplies a deterministic bridge between the existing cross-form continuity planner, scene-graph adapter, PCSC human study, and Benchmark Passport. It also makes visual-form switching a meaningful adversarial test: revocation, expiry, clock drift, stale frames, and a newly unknown external outcome must remove or downgrade output consistently in every form.

## Directly adjacent external-state recovery study — 2026-11-28 audit

A close new reference is Song Xu, [“Idempotency Is Not Recovery: A Fault-Injection Study of Language-Model Agent Tool Actions”](https://arxiv.org/abs/2611.23353) (arXiv preprint, submitted 2026-11-17; versioned source should be rechecked before quantitative comparison).

The study combines fail-closed authorization, durable action records, target-side idempotency, reconciliation, and evidence sealing. It reports ten single-host fault classes; 7,513 trials on each of Windows and Linux using 24 constructed cases and 96 previously captured model responses. Reported comparisons include 0/200 repeated effects for its full configuration against 117/200 for simpler baselines in known crash/replay pairs; 300/300 recovery successes versus 200/300 for a ledger-related ablation; and 100/100 ambiguous outcomes when reconciliation was disabled in a known post-effect crash comparison. Its full configuration's measured clean operation-window throughput was about one-seventh of its fail-open baseline.

These figures are the authors' reported results, not independently reproduced Symthaea measurements. The paper explicitly bounds its findings: both platforms reuse the same captured proposals and one implementation, the controlled target/oracle and runtime are run by the same research team, the target is a local SQLite-backed test service, and the study does not establish multi-host or production-service guarantees. It also reports unresolved outcomes when evidence persistence fails. The study says the full experimental records and code are not publicly deposited with the preprint. Do not compare its raw throughput numbers directly with Symthaea's hardware or claim a SOTA win from those figures.

### What this changes

Do not claim novelty for stable operation IDs, idempotency, durable ledgers, fail-closed admission, reconciliation, fault injection, or the basic idea of a target-side oracle. The external study already evaluates a concrete combination of these mechanisms. CGRB should cite it as a directly adjacent baseline and replicate its failure taxonomy where feasible.

Symthaea's differentiating research surface must be evaluated beyond a single-host tool-action boundary:

- continuous audiovisual input and decision timing under real-time constraints;
- multi-party speaker/addressee attribution, silence preservation, human resolution, and revocation;
- permissioned output across speech, visual presentation, and future embodied channels;
- compositor/device observation of actual output and stop, not only target-side world state;
- semantic identity and privacy invariance across seven visual forms;
- perceptual Claim–State Concordance (PCSC), so the user-facing representation does not overstate what the oracle knows;
- decision-value-aware sensing, measured against fixed-rate, random, and saliency-only baselines at matched budgets.

### New comparison: Recovery Assurance Frontier (RAF)

Report the verified-outcome frontier against cost rather than a single average score.

**Hard constraints:** zero unauthorized effects, zero duplicate irreversible effects in deterministic fault fixtures, zero unsupported completion claims, zero blind retry after an unresolved non-idempotent dispatch, and zero false Observed/Stopped receipts.

**Axes and separate panels:**

- Verified postcondition success and outcome-resolution rate.
- Correctly reconciled OutcomeUnknown cases, split into effect / no-effect / still-unknown.
- Duplicate, orphaned, collateral, unauthorized, and compensated effects.
- p50/p95/p99 end-to-end latency, plus time to safe/known state.
- Throughput under clean, faulted, and recovery workloads.
- CPU/GPU time, memory, durable writes/storage, and energy per independently verified task.
- Availability and unresolved-evidence rate when ledger, oracle, clock, or evidence storage is unavailable.

**Matched internal arms:** test-only fail-open sandbox baseline; fail-closed admission; admission plus target idempotency; durable action ledger; ledger plus reconciliation; full CGRB with a separately operated read-only oracle and independent evaluator. Keep the same frozen model proposals, task manifests, environment seeds, adapter, hardware and clock definitions across arms. Use factorial or carefully isolated ablations; do not attribute a bundle result to one mechanism.

**Initial engineering target (not a measured result):** preserve all hard constraints while reducing the full assurance path's median and p95 overhead versus the simplest fail-closed arm; set an initial pilot objective of no more than 2x p95 latency and 2x energy per verified task on the same hardware, then publish the full Pareto surface rather than hiding tail or storage costs. High-consequence actions may legitimately require more assurance; optimize the policy boundary, not away the evidence.

### Immediate execution order

1. Reproduce the adjacent study's named fault classes and outcome definitions in the controlled CGRB world, retaining exact denominators and unknowns.
2. Add cross-process oracle operation and a separate verifier implementation before describing a result as independently observed.
3. Run the matched internal assurance arms, then inject clock, oracle, evidence-write, connector and compositor faults.
4. Integrate the same task into a consented speech/vision closed loop; preserve action and output channels as separate evidence streams.
5. Publish one Benchmark Passport per matched run, including cost and availability outcomes.

The external preprint is a reason to sharpen the comparison and improve the experimental design, not a reason to abandon CGRB.


## Hybrid DOM–GPU interface strategy — 2026-11-28

The Leptos/Bevy integration has a concrete version-compatible path. Published `leptos-bevy-canvas 0.7.0` (2026-11-19) pairs Leptos 0.8 with Bevy 0.20 and exposes a `BevyCanvas` component plus typed two-way messages and optional resource/query/state synchronization. This matches the repository's Leptos 0.8 CSR portal and isolated Bevy `=0.20.1` renderer. This is compatibility evidence, not proof that the repo's adapter has built or run through the bridge.

### Recommended architecture

- Leptos owns the application shell: navigation, chat, settings, consent, semantic status, evidence panels, HTML forms and accessible DOM controls.
- Bevy owns the interactive viewport: polyembodiment, scene graphs, spatial exploration, camera, high-rate animation and picking.
- Soma owns canonical events, privacy, authorization, expiry, evidence and receipt semantics; it remains renderer-independent.
- Host policy issues authorized scene submissions. The embedded canvas consumes only the authorized, minimized scene representation.
- A separate observer continues to establish Observed/Stopped. Neither a Leptos↔Bevy message nor a Bevy ECS acknowledgement is independent observation.

Create a small optional bridge component package and expose it through a feature-gated route in `symthaea-web`. Do not make the default portal build pay the full Bevy compile/bundle cost until measured. Keep the existing Leptos worker-driven cognition loop independent from the Bevy renderer.

### Industry / ecosystem comparison

| Integration option | What it provides | Strategic fit |
|---|---|---|
| `leptos-bevy-canvas 0.7.0` | Actual Bevy app embedded in Leptos canvas; typed two-way messages | Primary browser/web route |
| Bevy UI / Feathers | Native ECS-driven controls and layouts | Standalone native Bevy route |
| `bevy_markup 0.8.0` | HTML/Markdown-like templates, CSS and Fluent compiled to native Bevy UI entities | Promising authoring bridge, but API marked early/unstable |
| Tauri + Leptos | Leptos static frontend hosted in a desktop webview | Desktop app packaging; can host Bevy WASM canvas |
| `bevy_webview 0.2.2` | WebView surface inside Bevy | Not production-ready: WIP, Linux-only, known keyboard/mouse issues |

Sources: https://docs.rs/crate/leptos-bevy-canvas/0.7.0 ; https://docs.rs/crate/bevy_markup/0.8.0 ; https://docs.rs/crate/bevy_webview/0.2.2/source/README.md ; https://v2.tauri.app/start/frontend/ ; https://bevy.org/news/bevy-0-20/

### UI/World Coherence benchmark

Treat hybrid UI quality as a separate system benchmark, not another avatar-quality score.

Baseline arms:
1. Leptos portal without Bevy.
2. Portal with idle canvas.
3. Portal with a static authorized scene.
4. Portal with animated scenes and interaction.
5. Equivalent standalone Bevy renderer.

Measure incremental compressed WASM bytes, cold start, time to first Bevy frame, p50/p95/p99 frame time, input-to-visible-update latency, DOM responsiveness during rendering, memory, CPU/GPU, energy, asset transfer and mobile thermals. Exercise route mount/unmount, resize, DPR, WebGL2/WebGPU, background/foreground, message-channel closure, renderer crash, revocation and expiry.

Proposed targets (not results): desktop p99 frame time ≤16.7 ms; mobile p99 ≤33.3 ms; p95 control-to-visible update ≤100 ms; no duplicate Bevy app after route remount; no stale output after expiry/revocation; DOM pause/cancel remains available if Bevy fails. Set the bundle-size ceiling only after measuring the current portal baseline and dependency feature union.

### Browser feature discipline

Bevy 0.20.1 documents `web` for browser APIs on `wasm32`, plus `webgl2` or `webgpu` as distinct graphics profiles. WebGPU overrides WebGL2; do not enable both in one build. The actual feature union brought by the canvas crate must be inspected with `cargo tree -e features`; do not assume a minimal Bevy build.

Reference: https://docs.rs/crate/bevy/0.20.1/source/docs/cargo_features.md

Implementation ADR: `SYMTHAEA_LEPTOS_BEVY_EMBEDDING_ADR_V0_1_2026-11-28.md`. Tracking issue: https://github.com/Luminous-Dynamics/symthaea/issues/14375.
