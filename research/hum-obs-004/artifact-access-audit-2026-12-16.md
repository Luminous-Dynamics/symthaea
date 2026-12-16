# HUM-OBS-004 — Artifact and Reproduction Access Audit

**Snapshot:** 2026-12-16  
**Issue:** #14456  
**PR:** #14457  
**Purpose:** record what was inspected before selecting a runnable baseline. This is a metadata audit, not an evaluation run.

## λ₀ / OpenLambda

Repository: https://github.com/LambdaHumanoid/openlambda  
Inspected default-branch commit: 7f7646937bd27245d56b9bc9be6b6cac6653ba1e (2026-12-10).  
Repository code license: Apache-2.0 (LICENSE inspected; blob SHA 261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64).

### Confirmed source contents

- HUMANO all-in-one checkpoint and per-suite checkpoint links are present in the README; the news entry states HUMANO (Unitree G1 SONIC + Dex3) data and post-training support were added on 2026-12-03.
- SIMPLE six-task checkpoints and a prebuilt SIMPLE evaluation Docker image are linked.
- A G1 inference client, observation/policy/controller contracts, terminal tutorial and runtime configuration are present.
- The inference guide states that the policy client produces action batches through an external SONIC/Revo2 runtime; it does not equate a local protocol check or preview with physical validation.
- Live execution requires separately installed SONIC and hardware SDKs, timestamped camera input, signed motion-router services and explicit execution steps. The guide distinguishes model service, control runtime, robot initialization and action publishing.
- The public pretrained weights alone are not a validated task-specific deployment package; compatible processor, normalization data and data manifest are required.
- README reports λ₀ results: HUMANO joint 38.1% ID / 22.6% OOD; LocoManiLab 38.7%; G1 four-task real test 62.5% success / 80.4% progress over 40 trials per method. These remain author/project-reported until independently reproduced.
- README states that full HumanVerse Stage I/II training data are not publicly released because of licensing, privacy and institutional policy. This prevents claiming complete reproduction of the full training recipe from public materials alone.

### Baseline use decision

**Preferred first policy candidate:** HUMANO all-in-one checkpoint or one per-suite checkpoint, evaluated through the official HUMANO runner in a non-actuating simulation/evaluation path, subject to confirmation of:
1. exact checkpoint revision and digest;
2. checkpoint model-card license and downstream-use terms;
3. benchmark dataset, task split and evaluator revision;
4. SONIC/controller revision and observation/action schema;
5. serving hardware and VRAM requirements;
6. whether the runner supports the required action/observation adapter without the live G1 runtime.

The code repository being Apache-2.0 does not automatically make checkpoint weights, datasets, SONIC, hardware SDKs or third-party dependencies Apache-2.0. Verify each separately.

Do not use the live G1 execution client for the first Symthaea integration. Start with offline inference or the official simulation runner. The policy interface remains a source of untrusted proposed actions; existing UEC, authorization, plant-safety and qualification boundaries remain authoritative.

## LocoManiLab

Repository: https://github.com/Gamma-Robot/LocoManiLab  
Inspected default-branch commit: 660d7843e13e575f79b6ad23eb3b01a2e7cee228 (2026-12-09).  
Repository code license: MIT (README/license metadata inspected).

### Confirmed source contents

- The repository describes itself as a workflow for data collection, preparation, conversion, training, evaluation and deployment.
- The CPU sample-data workflow creates two short synthetic episodes. The README explicitly says this is not robot demonstration data or a training benchmark.
- The benchmark task file is src/locomanilab/benchmark/tasks.yaml; each task defines environment, scene, prompt, episode count, step budget, genuine-success threshold, SONIC variant and fixed-scene/reset-jitter seeds.
- The README says model integrations are retained research integrations and are not all freshly validated end-to-end. The model matrix repeats that CPU data tests and command-construction checks do not establish training quality, deployment readiness or task success.
- The Hub resource guide lists 234 benchmark tasks, simulator assets and selected GR00T, DM0.5, XR-1 and controller checkpoints.
- The 234-task dataset is listed as 33 GB; full asset preset as 3.4 GB (22,745 files); GR00T checkpoint 6.9 GB; DM0.5 23 GB; XR-1 11 GB; whole-body controller weights 1.2 GB.
- Task manifests and evaluator settings can be pinned, and the evaluation CLI supports per-task and task-set runs.
- Model adapters require external model environments, checkpoints, simulator and controller profiles. A listed integration does not imply end-to-end validation.

### Licensing boundary

- LocoManiLab's own code and Gamma Robotics assets are described as MIT.
- Third-party assets preserve their own licenses; the inspected resource guide identifies CC BY 4.0, ODC-BY 1.0 subsets and other per-file terms.
- It identifies two Objaverse objects as CC BY-NC 4.0; those assets must be excluded from any commercial-use corpus/runtime unless rights are separately cleared.
- Gated model backbones and upstream model/checkpoint integrations retain separate terms.

### Baseline use decision

LocoManiLab is the better task-manifest/evaluation-orchestration candidate after environment pinning, but its default CPU workflow is only a data-contract smoke test. Do not call that a benchmark baseline. A real policy baseline requires:
1. exact simulator checkout and assets;
2. exact task-manifest revision and task subset;
3. exact checkpoint and required gated backbones;
4. correct G1 controller and SONIC variant;
5. an adapter that preserves task reset, state, image, action and scoring semantics;
6. explicit GPU/VRAM and runtime budget;
7. third-party asset license filtering.

For an initial low-compute engineering check, the CPU sample can validate dataset tools only. For a benchmark result, run the official selected task suite with a named checkpoint and simulator.

## Resource implications for the current development machine

The known local development host has an RTX 2070 Mobile with 8 GB VRAM and 31 GiB system RAM. That is not evidence that any 2.2B or 16B model will fit or meet real-time deadlines.

- WE-Dream reports a 16B model and FP8 action-only inference on an RTX 5090. It is not the first local baseline for this host.
- LocoManiLab's listed GR00T checkpoint is 6.9 GB before runtime allocations and has a gated Cosmos backbone requirement; do not assume it fits in 8 GB VRAM.
- DM0.5 and XR-1 checkpoint files are larger than available VRAM if loaded wholly; quantization/offload would be a distinct, separately pinned configuration and would alter the baseline.
- λ₀ is approximately 2.2B parameters according to the project README; actual memory, runtime and compatibility still need explicit measurement. Parameter count alone is not a hardware admission.

Therefore the order is:
1. validate manifests and the offline action contract without loading a large model;
2. identify one checkpoint with a measured compatible serving footprint;
3. run a small official simulation task set;
4. only then scale to full suite or physical hardware.

## Claim ledger

| Claim | Current evidence status |
|---|---|
| λ₀ source code license is Apache-2.0 | Source file inspected |
| LocoManiLab source code license is MIT | README/license metadata inspected |
| λ₀ HUMANO/LocoManiLab/G1 reported numbers | Author/project-reported, not independently reproduced here |
| LocoManiLab CPU sample is a real benchmark run | **False** — synthetic data smoke test only |
| All LocoManiLab model adapters are end-to-end validated | **False** — upstream docs explicitly say they are not all revalidated |
| Full HumanVerse Stage I/II training data are publicly available | **False** according to OpenLambda README |
| Any model has been executed on the current host | Not tested |
| Any Symthaea policy has been evaluated | Not tested |
| Any physical safety or operational qualification is established | Not established |
