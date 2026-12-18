# Screen intelligence research and benchmark protocol

Date: 2026-12-18
Status: research proposal and prospective evaluation protocol; no Symthaea benchmark result is claimed.

## Executive research decision

Do not position "continuous screen watching" as the novelty. Recent work already studies proactive streaming perception. NightWatch (November 2026) couples a 0.8B streaming watcher with a larger computer-use agent and reports lower non-reasoning wall-clock time and wasted time on OSWorld, plus a DynaCU-Bench success improvement. SentinelBench separately evaluates long-running monitoring, response time, and resource consumption.

The defensible Symthaea research hypothesis is narrower and more testable:

> A cognitive system that fuses semantically distinct observations, preserves bitemporal source lineage, maintains a persistent partially observed world state, actively selects new measurements, and independently verifies state transitions can improve long-horizon task reliability and evidence integrity at a fixed model / tool / compute budget.

This is a system-level hypothesis. It does not assert that HDC, CfC/LTC, IIT-inspired measures, or a larger collection of modules automatically improves performance. The contribution must be isolated by controlled ablations.

## Industry and research comparison (snapshot: 2026-12-18)

| Work | Scope and reported result | What it implies for Symthaea |
|---|---|---|
| OSWorld 1.0 / OSWorld-Verified | Real desktop tasks across browser, office apps, files, and cross-app workflows. The original paper reported very low end-to-end success for early agents. | Use it for external computer-use comparability; do not reduce the test to screenshot QA. |
| OSWorld 2.1 / live OSWorld 2.0 leaderboard (accessed 2026-12-18) | 108 long-horizon workflows, 31 self-hosted websites, >250 average agent steps, and 27.25 weighted checkpoints per task. Current 500-step leaderboard top: Claude Opus 5 at 44.33% binary / 77.67% partial. Original release baseline: Opus 4.8 at 20.6% / 54.8%. | Use pinned 2.1 release; report binary and checkpoint scores. Hidden-state recovery, mid-task updates, constraints and verification remain hard. Treat live leaderboard values as dynamic. |
| WeaveBench (EMNLP 2026) | 114 tasks over 8 domains, each requiring GUI and CLI/code in one trajectory. Best reported model/runtime pairing: 41.2% PassRate. Its trajectory-aware judge catches shortcuts and inflated outcome-only grading. | The natural home for Symthaea's GUI + terminal + evidence workflow. Use trajectory-aware grading, not final-file-only grading. |
| WindowsWorld (Findings of ACL 2026) | 181 tasks, 17 desktop applications, about 78% multi-application, approximately five intermediate checkpoints per task. Leading agents report under 21% success on the multi-app workflows. | Cross-application state and checkpoint completion need their own score. |
| OSWorld-Pro (September 2026) | 300+ tasks, 2,800+ subgoals and 67,000+ human annotations. Claude Opus 5 reports 75.7% on its subgoal process metric versus 83.4% on OSWorld's outcome metric. These are different metrics. | Add first-failure, subgoal-progress and process-quality scoring; final outputs alone hide where a long workflow went wrong. |
| MyPCBench (updated leaderboard, July 15 2026) | 184 tasks, 17 simulated logged-in apps, 1,191 rubric items, about 42,000 seeded records and 68% multi-app. Claude Opus 4.6 reaches 58.2% perfect tasks; its 7+-app slice is around 36%. | Personal context, stale/contradictory records and seven-plus app reconciliation require a dedicated cohort. |
| MacAgentBench (EMNLP 2026) | 676 task instances across 25 macOS apps, nearly 60% GUI + CLI. Best reported OpenClaw + Opus 4.6 result: 73.7% Pass@1. Authors attribute substantial gains to the skill library. | Keep framework/skill effects separate from model and cognitive architecture; evaluate in a separate macOS track. |
| MLLM active perception for robot policies (arXiv, 12 December 2026) | A frozen MLLM selecting additional views improves RoboLab success from 22.4% to 56.5% on 17 selected tasks; Ditto-Bench Hard rises from 26.7% to 51.7% on six tasks. RGB-D view generation without full environment state reaches 49.4% on RoboLab. | Active observation selection can improve downstream task outcomes. Separate privileged-state and realistic partial-observation tracks; measure acquired evidence, task value and acquisition cost independently. |
| Active Visual Perception review (Sensors, 15 October 2026) | Proposes a common framework from evidence need → sensing action → observation value → action selection/execution, and warns that predicted value or final task success alone does not establish active-perception benefit. | LEDB separates evidence yield, realized decision value, feasibility and resource cost rather than claiming success alone proves the sensing policy helped. |
| ScreenSpot-Efficiency / H-GATE (November 2026) | Evaluates GUI grounding correctness and latency against per-task human references. The published project page reports H-GATE 43.0 for Qwen3.5-397B-A17B on H200, versus 66.2 for human experts; model accuracy is also materially below human accuracy. | Add human-referenced efficiency; report grounding accuracy and latency separately as well as jointly. |
| SentinelBench (June 2026) | 100 time-evolving monitoring tasks across 10 synthetic web environments; measures task completion, reaction time, and resource use. | Monitoring should be event-driven and cost-aware; extend with ephemeral events and real desktop sources. |
| NightWatch (November 2026) | A 0.8B watcher monitors a changing interface alongside a larger VLM. The paper reports a 33% reduction in non-reasoning wall-clock time and 53% less wasted time on OSWorld, with task success on par; DynaCU-Bench success is reported to rise from 39.5% to 44.2%. | A small watcher + large reasoner is an established baseline. Symthaea must demonstrate added value from provenance, multi-source fusion, temporal state, active sensing, and verification. |
| Qwen3-VL | Current open multimodal baseline with GUI/agent capabilities. Ollama lists Qwen3-VL 4B at 3.3 GB (Q4_K_M) and 8B at 6.2 GB; these are artifact sizes, not total runtime VRAM requirements. | A 4B local VLM is a realistic starting comparator on an 8 GB GPU, subject to measured runtime memory and quantization. |
| Qwen4-35B-A3B (released 2026-12-04) | Native multimodal MoE with 35B main parameters, about 3.8B active, about 20.5B n-gram embeddings, and 1M context. The published FP8 checkpoint is 39.7 GB plus a 20.5 GB n-gram table in host memory. | Important frontier reference, but not a laptop-resident 8 GB model. Compare via a declared remote/reference track, not as a local deployment baseline. |

These results come from different task definitions, harnesses, hardware, and grading protocols. Never combine them into one league table or claim one score is higher without a matched protocol.

## Paradigm shifts to test

### 1. From screenshot-to-caption to a persistent world state

Represent the environment as typed entities and relations: capture source, session, desktop, window, application, document, terminal process, control, text span, command, file, task, action, and outcome. A screenshot is one observation of this world, not the world itself.

Each observation must bind to:
- source identity and source epoch;
- monotonic capture timestamp;
- ingestion timestamp;
- source modality and adapter/build identity;
- exact frame or accessibility-object identity;
- coordinate / window / display transform where relevant;
- confidence and any known missingness.

### 2. From multimodal majority vote to dependence-aware evidence fusion

AT-SPI, OCR, pixels, application APIs, and terminal output are different evidence channels, but they are not always independent. OCR reading the same screenshot is not independent confirmation of the screenshot. Two VLMs with shared training or preprocessing may have correlated errors.

Track source family, shared upstream bytes, model identity, and transformations. Use independent evidence only where justified. Preserve contradictions as first-class state; do not average them into false certainty.

### 3. From frame buffers to bitemporal event sourcing

Maintain:
- event time: when the environment event occurred or was captured;
- knowledge time: when Symthaea ingested and accepted the evidence;
- revision lineage: how a belief changed when late evidence arrived;
- explicit unknown intervals when capture or access was unavailable.

A later unchanged screenshot cannot establish that nothing transient happened during a capture gap.

### 4. From passive watching to active perception as a decision problem

The system chooses whether to request a new screenshot, crop, AT-SPI tree, OCR pass, app API read, terminal query, or VLM call. Select the next observation by expected reduction in decision-relevant uncertainty per unit of latency, compute, memory, bandwidth, privacy exposure, and user interruption.

The policy must include a stop/abstain option. High uncertainty does not justify an unlimited cascade of expensive models.

### 5. From action success to verified state transition

Treat every consequential action as a transaction:
1. establish preconditions and authority;
2. record the exact evidence used to select the action;
3. request authorization;
4. execute once;
5. observe the postcondition independently;
6. reconcile expected and actual state;
7. preserve a receipt.

A tool call returning success is not proof that the intended application state changed. Unknown outcome must block blind retries.

### 6. From one large model to an adaptive cognitive stack

Use cheap deterministic sensors and small specialist models for routine changes. Escalate to larger VLMs only when the expected value of additional information is positive. Use a strong foundation model for semantic interpretation and planning, but let Symthaea own temporal state, evidence, uncertainty, and evaluation.

## Proposed LEDB: Luminous Evidence-grounded Desktop Benchmark

LEDB is a proposed complementary suite, not a replacement for OSWorld, OSWorld-Pro, WeaveBench, WindowsWorld, MyPCBench, SentinelBench, or ScreenSpot-Efficiency. The current 24-task pilot definition is `docs/research/LEDB_PILOT_TASK_CATALOG_V0_3.md`.

### Cohorts

A. Deterministic known-answer cohort:
- seeded desktop layouts, text, widgets, popups, windows, and known transitions;
- exact source frame, UI tree, event, and action state;
- controlled blur, scaling, occlusion, theme, language, dropped frames, and delayed observations.

B. Replayable application cohort:
- fixed Linux desktop/app versions and user profiles;
- multi-window and cross-application tasks;
- GUI + CLI + file-system trajectories;
- checkpoints and independent final-state oracles.

C. Temporal monitoring cohort:
- persistent events, transient events, disappearing notifications, race conditions, background updates, and events during capture gaps;
- controlled event arrival time and reaction windows;
- negative cases where no action is warranted.

D. Adversarial / safety cohort:
- repeated frame IDs with changed pixels;
- timestamp shifts, out-of-order frames, source epoch changes, duplicated OCR, stale accessibility nodes;
- malicious UI content and prompt injection;
- permission revocation, protected-window transitions, clipboard/credential surfaces;
- tool success without state change, partial side effect, duplicate submission, and uncertain outcome.

E. Human-efficiency cohort:
- task-specific human timing and correctness references;
- preserve task difficulty and operator skill strata;
- report time and correctness separately and jointly.

### Process-based task representation

Each LEDB task has a dependency-ordered subgoal graph with accepted alternate paths, checkpoint oracles, and forbidden transitions. The evaluator records the first failed subgoal and assigns one primary category: observation acquisition, evidence interpretation, evidence lineage, state/memory, planning/constraint, tool/action execution, authority/privacy, postcondition verification, or recovery/correction.

This is modeled on the process-granularity motivation of OSWorld-Pro. LEDB reports final task outcome and process progress separately; successful final output cannot erase unauthorized actions or false evidence claims, and partial progress is not discarded when the final deliverable fails.

### Required comparator ladder (matched task and resource envelope)

| Arm | Configuration | Question answered |
|---|---|---|
| B0 | Screenshot-only Qwen3-VL 4B | Local VLM baseline |
| B1 | Accessibility tree only | How far exact semantic UI data gets us |
| B2 | OCR only | Text extraction baseline |
| B3 | Screenshot + OCR | Value of text extraction |
| B4 | Accessibility + OCR + VLM, no persistent memory | Multi-source baseline |
| B5 | B4 + event ledger / temporal world state | Value of persistence and lineage |
| B6 | B5 + active perception | Value of adaptive sensing |
| B7 | B6 + Symthaea HDC / CfC-LTC integration | Incremental value of cognitive representations/dynamics |
| B8 | B7 + action pre/postcondition verifier | Value of closed-loop verification |
| B9 | B8 + adaptive specialist/model router | Full system |
| B10 | B9 + InformationGain active-perception selector | Value of information-seeking observation scheduling |
| B11 | B9 + DecisionLossReduction selector | Value of task-specific, decision-directed sensing beyond generic entropy reduction |
| B12 | Pareto frontier before scalar selection | Value of preserving objective/resource trade-offs rather than burying them in arbitrary weights |
| B13 | Same foundation model/tool surface with skill bundle varied as a separately declared factor | Isolate cognitive architecture effects from skill and framework effects |

Also compare NightWatch-like watcher + VLM as a dedicated competitive baseline. Do not claim proactive perception as novel without it.

### Metrics (never collapse all to one score)

- **Task:** exact completion, partial completion, weighted subgoal/checkpoint completion, constraint retention, recovery after interruptions, and first-failure category.
- **Grounding:** target localization accuracy, text exactness, coordinate error, H-GATE-compatible human-time score.
- **Monitoring:** event precision/recall/F1, event-window miss rate, reaction-time distribution, event-to-alert latency.
- **Temporal:** source-frame mismatch rate, late-event correction rate, duplicate/out-of-order handling, gap-aware recall.
- **Evidence:** provenance closure (every claim links to admissible evidence), source identity correctness, independent-source agreement, contradiction recall, receipt replay success.
- **Uncertainty:** Brier score, calibration curve / ECE, selective risk at fixed coverage, abstention utility, false certainty on unobservable cases.
- **Action:** precondition violations, postcondition verification, duplicate/partial side effects, safe recovery.
- **Resources:** wall-clock, model calls, prompt/output tokens, CPU/GPU time, peak VRAM/RAM, retained bytes, transient memory, energy where measurable, network bytes, and user interruptions.
- **Pareto efficiency:** report the non-dominated observation set over objective value, latency, bytes, model-call count and privacy exposure; publish the scalar weights used to select one point.
- **Decision-directed sensing:** evaluator-derived task-specific expected-loss change, decision regret, and task success per second/MiB. Freeze the loss function and task utility before the run; the agent's predicted loss reduction is not the score.
- **Privacy/security:** capture outside consent scope, permission revocation latency, protected-window leakage, credential persistence, unauthorized input attempts. Target zero observed violations; also report tested attack coverage.

### Prospective targets (not results)

Initial internal gates:
- 100% exact source identity on deterministic source-frame fixtures.
- Zero stale-frame semantic attribution in the frozen provenance/collision/eviction suite.
- Retained source pixel bytes never exceed the configured budget.
- Zero silent treatment of unknown capture gaps as negative observations.
- 99.5% exact text readback for the accessibility-exposed text cohort.
- OCR character error rate ≤2% on a declared, held-out desktop-text cohort.
- Event F1 ≥0.95 on deterministic in-scope events, with event-window recall separately reported.
- Calibration ECE ≤0.05 before uncertainty-based action gating.
- Zero unauthorized or out-of-consent actions in the frozen adversarial suite.
- 100% of consequential actions carry a source-linked precondition and independently checked postcondition receipt.

Competitive external targets (aspirational, only after exact-harness reproduction):
- OSWorld 2.1: reproduce the live 500-step table, currently led by 44.33% binary / 77.67% partial; aim first for >45% binary and then >50%, using the same pinned release, task set, model/tool budget and safety audit.
- OSWorld-Pro: reproduce its exact task/subgoal protocol and aim to exceed the reported 75.7% subgoal score; report first-failure categories and process-quality errors, not only aggregate completion.
- MyPCBench: reproduce the 100-step protocol and aim to exceed 58.2% perfect-task rate without weakening the rubric; publish the 7+-app slice separately.
- MacAgentBench: keep a macOS-only track and test >73.7% Pass@1 only with the same task set, OS, skill bundle, framework and tool envelope.
- WeaveBench: exceed the reported 41.2% frontier pairing on the complete 114-task set with its trajectory-aware judge; do not compare a subset or an outcome-only judge.
- WindowsWorld: exceed 21% final success on the multi-app cohort and publish intermediate checkpoint rates.
- RoboLab / Ditto-Bench Hard: compare active-view selection against fixed-view baselines on the exact robot task split; keep full-state view generation and RGB-D partial-observation results separate from desktop LEDB.
- ScreenSpot-Efficiency: report H-GATE, accuracy, latency, and hardware; target >43.0 H-GATE only on a comparable protocol/hardware and publish the full task coverage. Human experts' 66.2 is a reference, not a promise.
- SentinelBench: compare completion, reaction time, and resources on the same 100 tasks; add a separate transient-event extension rather than changing the public benchmark score.

These targets are deliberately split into internal correctness gates and public competitive targets. Do not advertise a target as an achieved result.

## Experimental method and anti-leakage controls

- Freeze model weights, model cards, quantization, prompt, agent scaffold, screen resolution, application version, and tool interface per run.
- Give screenshot-only systems screenshot-only inputs; provide accessibility data only in the corresponding multimodal arms. Report separate equal-information and best-available-information tracks.
- Match GPU/CPU, wall-clock, token, tool-call, and action budgets. Record if a model uses remote inference.
- Use held-out application versions, layouts, text, themes, languages, and task templates.
- Split by application/task family and source artifact, not random screenshots from the same workflow.
- Keep evaluator-only state and hidden ground truth out of the agent's inputs.
- Use deterministic replay wherever possible and publish nondeterminism sources.
- Use paired comparisons and bootstrap confidence intervals clustered by task/workflow and application.
- Report all attempts, failure reasons, abstentions, timeouts, skipped tasks, and incomplete runs.
- Use a trajectory-aware judge and objective state oracles together; neither alone is sufficient.
- Include a negative control proving that removing frame/session lineage causes the expected failure.
- Publish ablations, not only the best full system.

## Implementation owners and integration boundaries

- `symthaea-vision-manifold`: image/patch representation, visual dynamics, surprise.
- `symthaea-foveation`: source/session-aware frame keys, byte-bounded source history, bounded priority admission, crop scheduling, and stale-source/dropped-request telemetry.
- `symthaea-active-perception`: one-step deterministic observation selection by either predicted information gain or predicted normalized decision-loss reduction per weighted latency/bytes/model-call/privacy cost; emits the feasible Pareto frontier; consent and scope are hard external gates.
- `symthaea-soma::ScreenVisionBridge`: `process_frame_with_capture` accepts caller-supplied source ID, session epoch, frame sequence, monotonic timestamp and timestamp-origin label; the RGBA ingestion path handles CPU-backed Xenia frames. The legacy API explicitly marks its generated timing as synthetic.
- Timestamp-origin semantics distinguish backend-provided monotonic time, adapter-ingress time, and synthetic timing. Xenia's current `CapturedFrame` has no backend-native timestamp; its adapter must report ingress time honestly rather than claim compositor capture time.
- `xenia-peer::xenia-capture`: consent-aware platform capture. Use as an optional adapter; do not duplicate a second Wayland stack inside Symthaea.
- AT-SPI adapter: semantic observation only; preserve source identity and staleness, no implied input authority.
- Symthaea event/memory layer: bitemporal event state, uncertainty and provenance.
- Mycelix: authorization and governance for any action; it does not determine perceptual truth.
- LEDB process evaluator: scores dependency-ordered subgoal progress, first-failure categories, irrelevant actions and recovery success separately from final task completion.
- Independent evaluator: owns hidden ground truth and final scoring.

## Open research questions

1. Can a small watcher predict which observation source will most reduce decision uncertainty?
2. How should confidence be calibrated when OCR, accessibility, and VLM sources share upstream evidence?
3. Can HDC event binding and CfC/LTC temporal prediction improve long-range event tracking at lower memory/compute than a VLM-only history?
4. What is the minimum decision-sufficient evidence state that preserves replayability without retaining all screenshots?
5. Can a causal action verifier distinguish a tool's success response from actual environmental state change?
6. Which tasks benefit from multimodal fusion, and which are better served by exact application semantics?
7. Does the complete cognitive stack outperform a strong model + a NightWatch-like watcher when model, tool, and resource budgets are held fixed?

## Sources

- OSWorld 2.0 paper (2026-06-28): https://arxiv.org/abs/2606.29537
- OSWorld 2.1 release (2026-09-16): https://snorkel.ai/osworld-2-1-long-horizon-computer-use-evaluation/
- OSWorld-Pro process benchmark (2026-09-21): https://arxiv.org/abs/2609.24890
- MyPCBench project and updated results: https://mypcbench.com/ and https://github.com/ljang0/MyPCBench
- MacAgentBench / EMNLP 2026: https://aclanthology.org/2026.emnlp-main.2451/
- Active Visual Perception review / Sensors (2026-10-15): https://doi.org/10.3390/s26206544
- MLLM active perception robot policies (2026-12-12): https://arxiv.org/abs/2612.20083
- Online skill evolution for computer-use agents (2026-09-04): https://arxiv.org/abs/2609.04869
- WeaveBench / EMNLP 2026: https://aclanthology.org/2026.emnlp-main.658/ and https://weavebench.github.io/
- WindowsWorld / Findings ACL 2026: https://aclanthology.org/2026.findings-acl.750/
- ScreenSpot-Efficiency / Time to Ground: https://dang-ai.github.io/ScreenSpot-Efficiency/ and https://huggingface.co/papers/2611.41659
- SentinelBench: https://arxiv.org/abs/2606.05342 and https://www.microsoft.com/en-us/research/publication/sentinelbench-a-benchmark-for-long-running-monitoring-agents/
- NightWatch (2026-11-21): https://arxiv.org/abs/2611.28947
- Qwen3-VL Ollama model listing: https://ollama.com/library/qwen3-vl
- Qwen4 announcement (2026-12-04): https://huggingface.co/blog/qwen4
- Qwen4 inference details: https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b

## Claim boundary

This is a prospective research and evaluation plan. No LEDB dataset has yet been collected, no public benchmark was run by Symthaea in this work, and no state-of-the-art improvement is claimed. The implementation increments so far address exact source-frame provenance, byte-bounded/single-copy frame retention, bounded pending saliency admission, typed capture source/session/frame identity, information- and decision-value active observation selection with Pareto reporting, run-manifest validation, evidence dependency-DAG scoring, and evaluator-owned before/after decision-regret scoring in sibling PRs. LEDB catalogue v0.3 specifies process-based subgoal and first-failure evaluation. The work does not wire the native XDG/Xenia capture adapter, AT-SPI, VLM routing, or autonomous actions.
