# HUM-OBS-004 — Late-2026 Humanoid Benchmark and Baseline Admission

**Status:** research specification / source-dated candidate profiles  
**Snapshot:** 2026-12-16  
**Issue:** [#14456](https://github.com/Luminous-Dynamics/symthaea/issues/14456)  
**Parent:** [HUM-OBS-001 / #4780](https://github.com/Luminous-Dynamics/symthaea/issues/4780)  
**Authority:** benchmark metadata and evaluation planning only; no physical, safety, qualification, deployment, or actuation authority.

## Executive decision

The late-2026 humanoid field has moved beyond narrow tabletop manipulation. Public work now includes broad generalist humanoid suites, coordinated loco-manipulation, dexterous/tactile work, real-robot model comparisons, and room-scale long-horizon skill composition.

HUM-OBS already owns the Observatory, result identity, evidence admission and non-aggregated capability matrix. This tranche extends that existing programme with source-dated profiles. It does **not** create another robotics API, capability ontology, result ledger, safety monitor, or benchmark framework.

The central research question is:

> Can Symthaea improve reliability, recovery, evidence quality, calibration and transfer when composed around strong external policies, while preserving the underlying policy and controller and without worsening task performance or physical safety?

This question must be tested with matched policy/controller arms. A policy's locomotion or manipulation achievement must not be attributed to Symthaea merely because Symthaea records or supervises it.

## Why the benchmark set must be plural

The new benchmark suites measure different things. Their headline percentages are not a common unit:

| Benchmark | Evaluation shape | What it reveals | Important limitation |
|---|---|---|---|
| HUMANO | 100 tasks, eight suites, 90 scenes; ID plus multiple OOD shifts | Generalist task breadth and structured distribution shift | Primarily benchmark/simulation evidence; its preliminary sim-to-real results are a separate evidence class |
| LocoMan | 121 tasks, six capability classes, 14,510 demos, 301 objects, 384 reconstructed scenes | Active lower-body engagement, coordinated loco-manipulation, unseen tasks | Distinct from LocoManiLab; do not conflate similarly named suites |
| LocoManiLab | 234 atomic/compositional tasks, five household scene categories, controller and policy comparisons | Policy/controller compatibility, perturbation robustness, sim-to-real task pairs | Results depend on its task definitions, shared controller and fixed evaluation settings |
| HumanoidDojo | 40 main tasks, four simulated environments; separate dexterity, tactile and real tracks | Whole-body coordination, stage-wise progress, tactile and hand dexterity | Separate Main/Dex/Tac/Real denominators and evidence classes |
| CurrentDojo | 18 tasks across four real robot platforms; over 1,000 scored trials | Differences hidden by tabletop tasks, active perception, terrain, humanoid and hand control | Small task count but valuable physical evidence; report by robot/capability |
| WE-Dream room-scale suite | Nine G1 household tasks; ID/L1/L2 | Long-horizon task composition and generalization to unseen positions/objects/backgrounds | A separate real-robot protocol; not comparable to HUMANO or LocoManiLab totals |

### Source profiles

#### HUMANO

- Paper: [arXiv:2611.41337](https://arxiv.org/abs/2611.41337), submitted 2026-11-30.
- 100 tasks in eight suites, 90 interactive scenes, over 2,000 object assets.
- Paper describes 5,000 ID demonstrations, 30,000 OOD demonstrations, and 17,500 evaluation episodes across ID and seven OOD settings.
- Shared SONIC-based motion-latent interface.
- Relevant shifts include distractors, lighting, background, camera viewpoint, sensor noise, robot initialization and language.
- **Admission use:** report overall and per-suite ID results, each OOD family, long-horizon composition, and the exact robot/controller interface. Do not pool OOD strata if one difficult family is hidden.

#### LocoMan

- Paper: [arXiv:2612.01678](https://arxiv.org/abs/2612.01678), submitted 2026-12-01 (revised 2026-12-02).
- 121 tasks across six capability categories; 14,510 demonstrations, 301 objects, 42.37 hours of motion, and 384 3D Gaussian Splatting scenes.
- Evaluations cover policy capability, high-/low-level policy integration, sim-to-real transfer and unseen-task generalization.
- **Admission use:** preserve its separate task families and policy/controller compatibility results. Do not call this LocoManiLab.

#### LocoManiLab

- Paper: [arXiv:2610.30876](https://arxiv.org/abs/2610.30876).
- Official repository: [Gamma-Robot/LocoManiLab](https://github.com/Gamma-Robot/LocoManiLab).
- 234 atomic and compositional tasks across five household scene categories; 51.5 hours of simulated teleoperation. The paper studies 12 policies with a shared controller, two policies across five controllers, perturbations, data mixtures and three matched simulated/physical task setups.
- Repository describes task manifests, simulator assets, checkpoints and evaluation instructions.
- **Admission use:** the best first candidate for a reproducible software-side external baseline after license, simulator, checkpoint and evaluator pins are checked. The profile must name controller and SONIC variant; task counts alone do not make runs comparable.

#### HumanoidDojo

- Paper: [arXiv:2612.11989](https://arxiv.org/abs/2612.11989), submitted 2026-12-07.
- Main: 40 tasks across three difficulty levels and four realistic simulated environments.
- Dex: four whole-body dexterous tasks using a 20-DoF hand.
- Tac: eight tactile tasks.
- Real: four real-world tasks.
- Stage-wise progress is explicitly part of its evaluation.
- **Admission use:** keep Main, Dex, Tac and Real results separate; report stage progress as well as terminal completion. This is a strong complement to broad suites rather than a replacement.

#### CurrentDojo

- Paper: [arXiv:2612.19531](https://arxiv.org/abs/2612.19531), submitted 2026-12-12.
- 18 tasks across four real robot platforms, six capabilities and over 1,000 scored trials.
- Evaluates instruction following, active perception, loco-manipulation, terrain traversal, dexterity and tool use.
- The authors report substantially more separation on humanoid/dexterous-hand tasks than fixed-base bimanual tasks.
- **Admission use:** prioritize physical outcomes, task-level breakdown, exact platform configuration, interventions and failure taxonomy. Do not infer broad general-purpose competence from 18 tasks.

#### WE-Dream

- Paper: [arXiv:2612.10741](https://arxiv.org/abs/2612.10741), submitted 2026-12-07.
- 16B humanoid world-action model with latent-action pretraining from up to 10,000 hours of egocentric human video.
- Nine long-horizon household tasks on Unitree G1. Evaluation strata: ID, L1 (new positions, objects and backgrounds) and L2 (unseen compositions of learned skills).
- Authors report margins over their strongest external baseline of 42.2, 51.7 and 65.0 percentage points on ID/L1/L2 respectively. Those margins apply only to the paper's suite and its own comparator.
- Paper/project reports research availability of code, model weights and data; exact use licenses, artifact digests, access restrictions and runtime requirements must be verified before an execution plan.
- **Admission use:** a high-value real-hardware long-horizon comparison. It must remain distinct from HUMANO ID/OOD and other task percentages.

## Baseline profiles and evidence grades

### HUMANO leaderboard: λ₀, HEX and protocol separation

Official source snapshot: [Symbiosis-Robotics/HUMANO](https://github.com/Symbiosis-Robotics/HUMANO), main commit `8022d1af8e5be0e7a30cdfcbac4f15ab6e3707bc` (2026-12-14). These values are official-source leaderboard reports, not reproduced by Symthaea.

**Joint protocol** — one jointly trained checkpoint across all eight suites:

| Policy | ID task avg. | ID suite avg. | OOD task avg. | OOD suite avg. |
|---|---:|---:|---:|---:|
| λ₀ | 38.1% | 41.3% | 22.6% | 28.9% |
| HEX | 36.5% | 38.6% | 18.7% | 23.6% |
| GR00T N1.7 | 19.5% | 21.8% | 14.1% | 15.5% |

The Joint aggregate favors λ₀ in this snapshot, but per-suite results expose different capability profiles. HEX reports higher task averages on Spatial (38.8 vs. λ₀ 35.0), Object (61.6 vs. 50.4), Goal (21.2 vs. 12.0), and Long-Horizon (17.8 vs. 15.2). λ₀ leads Basic (71.2 vs. 70.8), Advanced (53.2 vs. 46.8), Movement (71.2 vs. 48.0), and Conditional (22.4 vs. 3.6). This is a concrete reason to retain a capability vector rather than a scalar model rank.

**Per-Suite protocol** — separate checkpoint per suite — produces a different ordering:

| Policy family | ID task avg. | OOD task avg. |
|---|---:|---:|
| CHAMP | 33.4% | 19.4% |
| GR00T N1.7 | 27.8% | 19.3% |
| λ₀ | 16.8% | 11.7% |

The conclusion is not “λ₀ is the SOTA humanoid policy.” The defensible conclusion is narrower: λ₀ leads the reported Joint aggregate in this HUMANO snapshot, while CHAMP and GR00T N1.7 lead the reported Per-Suite task averages. Joint and Per-Suite results must not be pooled, and Task Avg. and Suite Avg. are different metrics.

This comparison changes the Symthaea research target: do not merely try to beat a leaderboard aggregate. First preserve the official task outcome of a fixed external policy, then test whether Symthaea adds independently measured calibration, fault detection, recovery, evidence integrity, operator-burden reduction and transfer. Those outcomes remain separate score planes.

### λ₀ / OpenLambda

- Repository: [LambdaHumanoid/openlambda](https://github.com/LambdaHumanoid/openlambda).
- Project page: [lambdahumanoid.github.io](https://lambdahumanoid.github.io/).
- The repository provides training/inference code, data-alignment tools, selected checkpoints and SIMPLE evaluation support.
- Author/project-reported results (not reproduced by Symthaea in this tranche):
  - HUMANO joint: 38.1% ID / 22.6% OOD with one policy across eight suites.
  - LocoManiLab: 38.7% overall success across 234 tasks; project page reports third place.
  - Unitree G1: 62.5% success / 80.4% progress across four real tasks, 40 trials per method.
- The repository README states that full HumanVerse Stage I/II pretraining/mid-training data are not publicly released because of data licensing, privacy and institutional-policy constraints. Selected-checkpoint evaluation is therefore distinct from full training-recipe reproduction.
- **Admission status:** public code and selected checkpoint route identified; exact commit, checkpoint digest, checkpoint license, hardware and environment requirements must be pinned before a run. Results above are author-reported external references, not local reproductions.

### WB-RSI

- Paper: [arXiv:2611.41697](https://arxiv.org/abs/2611.41697), submitted 2026-11-30.
- Describes an agentic self-evolving harness using verified experience memory, reusable skills, world-model planning, active perception and failure recovery without updating foundation-model weights between deployment rounds.
- Authors report 90% mean success on five physical Unitree G1 loco-manipulation tasks.
- **Admission status:** paper-reported comparator. This source pass did not establish a runnable public artifact/complete reproduction package. Do not label it a reproduced baseline or compare its five-task mean directly with larger benchmark totals.

### WE-Dream as a model baseline

WE-Dream is both a benchmark and a policy. The policy profile must bind the exact model/checkpoint/repository/config/runtime and its own nine-task suite. A reported percentage-point margin against another paper's comparator is not a standalone success rate and cannot be transferred to other benchmark scorecards.

## Score planes — no aggregate humanoid score

HUM-OBS should retain separate planes:

1. **Official task outcome:** official benchmark success, progress/stage completion, timeout and time-to-completion; preserve original denominators and scorer.
2. **Whole-body quality:** falls, balance loss, foot/contact constraints, collision/contact violations, grasp retention, drops and task-specific constraints when the benchmark exposes the necessary observations.
3. **Generalization:** per-shift OOD results for position, object, lighting, background, viewpoint, sensor noise, robot initialization, terrain, language and unseen compositions.
4. **Recovery:** recoverable-fault detection, recovery success, recovery latency/cost, unsafe recovery attempts, correct stops/deferrals and false-abstention rate.
5. **Evidence/calibration:** calibration by task/fault family, coverage-risk curves, false permits, observation completeness and execution-receipt completeness. This overlay must not replace official benchmark metrics.
6. **Human burden:** interventions, teleoperation time, overrides, assistance requests and operator workload.
7. **Resources:** policy/full-loop p50 and p95 latency, memory/VRAM, model queries/tokens, simulator calls, energy per trial and successful task, human data hours, adaptation demos and engineering time.
8. **Transfer:** source/target morphology, zero-shot/few-shot/fine-tuned designation, calibration/data budgets, manual retargeting, sensor mapping, controller changes, time and compute.

Averaging these into one number would obscure critical non-compensatory failures.

## Matched Symthaea ablation

Where the interfaces permit, compare:

| Arm | Configuration | What it isolates |
|---|---|---|
| B0 | Pinned external policy + official controller | Baseline policy and controller capability |
| B1 | B0 + existing Symthaea observation/authority boundary; no learned-policy changes | Effect of system-level boundary integration |
| B2 | B1 + current qualified embodiment/capability and typed residual evidence | Capability/evidence contribution |
| B3 | B2 + bounded policy-neutral active-observation proposals | Decision value of active observation |
| B4 | B3 + existing qualification-preserving skill reuse/recovery | Value of existing learned experience and recovery mechanisms |
| B5 | B4 + recipient-local validation of transferred experience | Fleet transfer contribution, only after its evidence/provenance owners qualify |

This is an evaluation design over existing Symthaea components, not a request to recreate UEC #1274, safety split #1276, typed residual #1272, affordances #637, qualification/change control #1398–#1414, or adaptation quarantine #1430.

Keep the policy checkpoint, controller, action interface, prompts, task horizon/budget, observation history, safety profile and randomization fixed within each paired comparison. Report requested and applied action changes; a supervisor that silently alters the policy's action distribution is part of the intervention and must be accounted for.

## Statistical and reproducibility contract

Every admitted run must pin:
- source commit and dirty-tree status;
- checkpoint/model and configuration digests;
- dataset, split, version and use license;
- simulator, assets, controller and success-threshold version;
- robot model, firmware, morphology, sensors, end effector and calibration;
- action/observation schemas, prompt, task horizon, reset distribution and seed;
- authority/safety profile and scorer/evaluator revision;
- all eligible, attempted, refused, unsupported, timed-out, interrupted and excluded cases.

Use paired scenes/seeds only where the pairing is meaningful. Preregister physical trial counts. Report confidence intervals, per-task/per-suite/per-shift results and all failures. Preserve paper-reported, author-run, locally reproduced, independently reproduced, simulation, HIL and physical evidence as distinct statuses.

No SOTA or superiority claim until the exact artifacts and official scoring protocol are independently reproduced with matched budgets and denominators.

## Implementation order

1. Admit source-dated profiles and artifact/use-status fields; no dataset or checkpoint download in this documentation tranche.
2. Validate profile completeness and incompatible-comparison rules using existing HUM-OBS manifest and execution receipt contracts.
3. Prefer λ₀ + HUMANO or LocoManiLab for the first runnable software baseline once its exact commit/checkpoint, license, simulator and evaluator are pinned.
4. Plan CurrentDojo and WE-Dream physical campaigns separately; do not simulate their reported hardware evidence.
5. Use WB-RSI as paper-only until executable materials are verified.
6. Produce a matched ablation report that can show improvement, no effect or regression. Null results are valid.

## Non-claims

This document does not establish that any Symthaea policy was trained, evaluated, improved or physically deployed. It does not establish a new robot capability, safety certification, operational authority, benchmark pass, reproduced SOTA result, or legal right to use any dataset/checkpoint. It is a source-dated benchmark-admission specification only.

## References

- HUMANO: https://arxiv.org/abs/2611.41337
- LocoMan: https://arxiv.org/abs/2612.01678
- LocoManiLab: https://arxiv.org/abs/2610.30876
- LocoManiLab source: https://github.com/Gamma-Robot/LocoManiLab
- HumanoidDojo: https://arxiv.org/abs/2612.11989
- CurrentDojo: https://arxiv.org/abs/2612.19531
- WE-Dream: https://arxiv.org/abs/2612.10741
- WB-RSI: https://arxiv.org/abs/2611.41697
- λ₀/OpenLambda: https://github.com/LambdaHumanoid/openlambda
- λ₀ project: https://lambdahumanoid.github.io/\n- HUMANO leaderboard snapshot (λ₀ / HEX / GR00T): https://github.com/Symbiosis-Robotics/HUMANO/blob/main/README.md\n- HEX project: https://hex-humanoid.github.io/
