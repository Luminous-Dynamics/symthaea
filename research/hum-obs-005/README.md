# HUM-OBS-005 — Lambda0 / HUMANO Adapter Runbook

**Status:** research adapter prototype; simulation-only; not yet connected to a HUM-OBS typed evidence importer.  
**Issue:** https://github.com/Luminous-Dynamics/symthaea/issues/14463  
**Parent:** https://github.com/Luminous-Dynamics/symthaea/issues/4780  
**Snapshot:** 2026-12-16

## Scope and non-claims

This adapter implements HUMANO's supported load_policy(checkpoint), predict(observation), reset() interface and calls a separately running Lambda0 HTTP inference server. It does not implement a new policy, train a model, change a controller, publish actuator commands, connect to a physical robot, or grant Symthaea execution authority.

It is a Python boundary adapter because HUMANO's external-policy protocol is Python. The Symthaea cognitive/runtime core remains Rust-first; no Python dependency is added to the Rust workspace.

The adapter is not a reproduction of Lambda0's published leaderboard result. It is a new, explicitly identified compatibility path. A well-formed response or one successful episode is not a benchmark pass.

## Verified interface contract

| Item | Lambda0 HUMANO checkpoint | HUMANO external Policy | Adapter behavior |
|---|---:|---:|---|
| Action space | robot_sonic_dex3, ID 5 | SONIC + Dex3 | Require exact name and ID |
| Proprioception | 46 | 46 | Preserve declared state order |
| Action dimensions | 78 | 78 | No coordinate conversion |
| Action horizon | 50 | 40 | prefix_crop_v1: take rows 0–39 only |
| Normalization | Checkpoint-bound q01/q99 | Physical action values expected | Lambda0 server owns normalization; adapter does none |
| Policy service | GET /health, POST /act | HUMANO policy service | Loopback-to-loopback HTTP only |

State order is: left_leg[6], right_leg[6], waist[3], left_arm[7], left_hand[7], right_arm[7], right_hand[7], projected_gravity[3].

Action order is: sonic_motion[64], left_dex3[7], right_dex3[7].

### Coordinate provenance gate

The selected normalization file must declare `coordinate_contract: humano_g1_sonic_dex3_v1`; the adapter now rejects a missing or different value even when the action-space name and 46D/78D dimensions happen to match. The adapter also binds the checkpoint's resolved `state_conditioning_mode`, `state_discrete_bins`, and `use_proprio=true` to Lambda0 `/health`; these change model conditioning semantics and cannot be treated as incidental server settings. OpenLambda's HUMANO episode handler pins that contract and directly concatenates `action.motion_token`, `teleop.left_hand_joints`, and `teleop.right_hand_joints` without a permutation ([source commit](https://github.com/LambdaHumanoid/openlambda/blob/6acb200ed64f9d91fa754cd4dc1e69a42212d275/src/openlambda/data/domain_handler/humano.py)). HUMANO's dataset mapping declares these hand columns as the online 7-DoF absolute-radian targets in action-joint order ([HUMANO data-format source](https://github.com/Symbiosis-Robotics/HUMANO/blob/8022d1af8e5be0e7a30cdfcbac4f15ab6e3707bc/docs/data/format.md), [policy interface](https://github.com/Symbiosis-Robotics/HUMANO/blob/8022d1af8e5be0e7a30cdfcbac4f15ab6e3707bc/docs/benchmark/evaluation.md)). Therefore the adapter preserves the 14 hand-action coordinates without a permutation; the model server performs the checkpoint-bound denormalization before they reach the adapter.

The only compatibility transform implemented in this tranche is the earliest-40-row prefix of the 50-row prediction. There is no temporal resampling, interpolation, clipping, normalization, denormalization, or reordering. This changes the action chunk presented to HUMANO and must be recorded in every run receipt.

**Unverified compatibility hypothesis:** the inspected public OpenLambda and HUMANO sources define the 50-row and 40-row interfaces, but did not expose a public reference implementation proving that prefix-cropping the first 40 rows is the exact transform used for the published λ₀ HUMANO leaderboard evaluation. Treat this adapter as a new, clearly labeled compatibility profile. A smoke run can establish protocol connectivity only; it cannot reproduce or substantiate λ₀'s leaderboard result. Before any confirmatory comparison, obtain the official conversion implementation or explicit source/owner confirmation and freeze the transform in the run manifest.

## Critical gate: embodiment identity

The public Lambda0 model card and checkpoint configuration identify action-space ID 5, dimensions 46/78, and the model's domain count. They do not establish the HUMANO training-time embodiment_id mapping. The adapter therefore refuses to start without both:

- LAMBDA0_EMBODIMENT_ID: explicit integer in the checkpoint's domain range;
- LAMBDA0_EMBODIMENT_EVIDENCE_REF: exact source reference that establishes that this ID was used for the selected checkpoint/dataset.

Do not guess from sample/example metadata (including example ID 0). An ID that is merely in range is not proof that it matches the model's training mapping. If the mapping cannot be verified from checkpoint/training metadata or its owner, the first evaluation is blocked.

## Other initialization gates

The adapter also requires:

- LAMBDA0_NORMALIZATION_DATASET: an exact dataset key present in the checkpoint's data_bundle/manifest.json;
- a matching normalization JSON with robot_sonic_dex3, quantile_q01_q99_v1, 46-D proprio and 78-D actions;
- LAMBDA0_CHECKPOINT_REVISION: exact 40-character Hub repository revision;
- a hydrated checkpoint (the adapter rejects Git LFS pointer files and hashes all recognized model weight files);
- a fresh LAMBDA0_ADAPTER_RECEIPT_PATH that does not already exist;
- an already-running Lambda0 service whose /health response matches the exact checkpoint path, normalization dataset, action-space ID, embodiment ID, inference-step count, base inference seed and rtc_enabled=false.

The adapter writes a new mode-0600 receipt. It contains the model weight-tree digest and per-weight-file hashes, config/manifest/normalization/adapter-source hashes, checkpoint revision, embodiment reference, inference settings, state-conditioning mode/bin count, and horizon transform. It never overwrites an existing receipt.

## Environment variables

Set these in the HUMANO policy-server process. Do not put secrets in the receipt; this adapter does not require any.

| Variable | Required | Meaning |
|---|---|---|
| LAMBDA0_BASE_URL | No; defaults to http://127.0.0.1:8010 | Loopback Lambda0 server URL |
| LAMBDA0_NORMALIZATION_DATASET | Yes | Exact key in checkpoint manifest |
| LAMBDA0_NORMALIZATION_PATH | No | Defaults to data_bundle/stats/{dataset}.json beside checkpoint root |
| LAMBDA0_EMBODIMENT_ID | Yes | Verified training-time integer, not guessed |
| LAMBDA0_EMBODIMENT_EVIDENCE_REF | Yes | Exact provenance reference for the ID mapping |
| LAMBDA0_CHECKPOINT_REVISION | Yes | Exact 40-hex model-repository revision |
| LAMBDA0_ADAPTER_RECEIPT_PATH | Yes | New, run-specific receipt path |
| LAMBDA0_INFERENCE_STEPS | No; defaults to 10 | Must match Lambda0 server health |
| LAMBDA0_BASE_INFERENCE_SEED | Yes | Fixed non-negative server seed; must match health |
| LAMBDA0_TIMEOUT_SECONDS | No; defaults to 30 | Positive finite HTTP request timeout |
| LAMBDA0_SESSION_NAMESPACE | No; defaults to humano-lambda0 | Stable prefix for per-episode model session IDs |

The adapter binds HUMANO's episode inference_seed to the Lambda0 session identity and requires it to remain constant inside that episode. Lambda0's base inference seed is also pinned and health-checked.

## Run sequence

Use two separate Python environments: OpenLambda supports Python 3.11/3.12, while the HUMANO repository uses its own Python 3.10 environment. The model server and policy adapter are separate processes.

### 1. Prepare and pin the checkpoint

Use a per-suite checkpoint for the initial run, for example basic/ from lambda-humanoid/lambda0-humano-checkpoints. This is the Per-Suite protocol. Do not substitute the all-in-one/joint checkpoint or lambda0-midtrain-100k without separately verifying its model card, post-training status, action contract and source revision.

Download only after confirming license/use terms and available storage. Pin the exact Hub revision, then record the actual weight/config/manifest/normalization hashes. The adapter itself hashes the files present when it starts; the receipt is the run-side artifact identity. It does not fetch or update the checkpoint.

Inspect the manifest to choose the exact normalization dataset key:

    python - <<'PY'
    import json, pathlib
    checkpoint = pathlib.Path("/absolute/path/to/basic-checkpoint")
    manifest = json.loads((checkpoint / "data_bundle/manifest.json").read_text())
    print("datasets:")
    for name in sorted(manifest["datasets"]):
        print(name)
    PY

Select the matching stats JSON for that dataset. Do not use a stats file from another suite or a different dataset name.

### 2. Start Lambda0 inference (OpenLambda environment)

    export CHECKPOINT="/absolute/path/to/basic-checkpoint"
    export DATASET="<exact-dataset-key-from-manifest>"
    export NORMALIZATION="$CHECKPOINT/data_bundle/stats/$DATASET.json"
    export EMBODIMENT_ID="<verified-training-time-id>"
    export BASE_SEED="0"
    export SERVER_OUTPUT="/absolute/path/to/new-lambda0-server-output"

    python scripts/serve.py \
      --model "$CHECKPOINT" \
      --output "$SERVER_OUTPUT" \
      --device cuda \
      --dtype float16 \
      --normalization "$NORMALIZATION" \
      --default-embodiment-id "$EMBODIMENT_ID" \
      --default-action-space-id 5 \
      --inference-seed "$BASE_SEED" \
      --inference-steps 10 \
      --host 127.0.0.1 \
      --port 8010

Do not add --rtc-training-max-delay; the adapter requires RTC to be disabled. Use a fresh --output directory. Keep this process and its checkpoint files unchanged for the full evaluation.

Use `float16` only after confirming CUDA/driver support and record the exact dtype, GPU model, compute capability and free VRAM in the run manifest. Use `bfloat16` only when `torch.cuda.is_bf16_supported()` returns true. Do not silently quantize, offload, change inference steps or substitute a different checkpoint to work around an out-of-memory failure; those are different baseline configurations and require a new identity receipt and matched evaluation.

Check /health before starting HUMANO. It must report the selected model path, dataset, action-space ID 5, explicit embodiment ID, inference steps 10, chosen base seed and rtc_enabled=false.

### 3. Start the HUMANO policy endpoint (HUMANO environment)

Use a second terminal and re-export the same absolute checkpoint, dataset, normalization, embodiment ID and base seed values. Set LAMBDA0_EMBODIMENT_EVIDENCE_REF to the exact file/URL proving the selected checkpoint's training-time ID mapping. The receipt path must be new for this evaluation run.

    export CHECKPOINT="/absolute/path/to/basic-checkpoint"
    export DATASET="<exact-dataset-key-from-manifest>"
    export NORMALIZATION="$CHECKPOINT/data_bundle/stats/$DATASET.json"
    export EMBODIMENT_ID="<verified-training-time-id>"
    export BASE_SEED="0"

    export LAMBDA0_BASE_URL="http://127.0.0.1:8010"
    export LAMBDA0_NORMALIZATION_DATASET="$DATASET"
    export LAMBDA0_NORMALIZATION_PATH="$NORMALIZATION"
    export LAMBDA0_EMBODIMENT_ID="$EMBODIMENT_ID"
    export LAMBDA0_EMBODIMENT_EVIDENCE_REF="<permalink-or-exact-artifact-reference>"
    export LAMBDA0_CHECKPOINT_REVISION="<40-character-hub-revision>"
    export LAMBDA0_ADAPTER_RECEIPT_PATH="$PWD/runs/evals/lambda0-basic/adapter-identity.json"
    export LAMBDA0_INFERENCE_STEPS="10"
    export LAMBDA0_BASE_INFERENCE_SEED="$BASE_SEED"
    export LAMBDA0_TIMEOUT_SECONDS="30"

    export SYMTHAEA_RESEARCH_ADAPTER="/absolute/path/to/symthaea/research/hum-obs-005"
    PYTHONPATH="$PWD/src:$SYMTHAEA_RESEARCH_ADAPTER" \
      python -m humano.policy.server \
        --adapter lambda0_humano_adapter:load_policy \
        --checkpoint "$CHECKPOINT" \
        --host 127.0.0.1 \
        --port 22085

The adapter calls Lambda0's /health once at startup, hashes the local checkpoint weights/config/manifest/normalization and adapter source, creates the identity receipt, then serves HUMANO action requests. It fails closed if any identity field or response shape differs.

### 4. Run the official HUMANO evaluator

First run one Basic ID episode as a connectivity/smoke check, not as a performance estimate. HUMANO's documentation explicitly treats a one-episode run as an integration check; use the official scorer and keep the resulting logs.

    HUMANO_EVAL_INSTRUCTION_SOURCE=data .venv/bin/python -m humano.cli.eval_task \
      humano/G1WholebodyGroundBoxPickTeleop-v0 remote \
      --host 127.0.0.1 --port 22085 \
      --data-format lerobot \
      --sim-mode mujoco_isaac \
      --data-dir data/eval/id/basic/G1WholebodyGroundBoxPickTeleop \
      --eval-dir runs/evals/lambda0-basic/ground-box-pick-smoke \
      --num-episodes 1 --episode-start 0 --num-workers 1 \
      --headless --no-save-video

Only after the smoke check, use the documented external-server suite launcher for Basic ID (10 tasks × 25 episodes), then each of the seven OOD conditions with the same per-suite checkpoint. Preserve the exact task data and all result files. One task's 25 episodes is a per-task denominator; the Basic suite comprises ten tasks. Do not call one episode a benchmark pass.

For the full Per-Suite protocol, repeat with each of the eight matching suite checkpoints and their own training-split normalization. The Joint protocol is a separate experiment requiring its own verified joint checkpoint and identity; it is not the same result as running eight independent per-suite models.

### 5. Evidence bundle

Retain, at minimum:
- adapter identity receipt;
- Lambda0 server info.json, command line, logs and health response;
- OpenLambda/HUMANO source revisions and checkpoint Hub revision;
- HUMANO task manifest, dataset/split revision and simulator/assets revision;
- HUMANO eval_resume.json, eval_metrics.jsonl, eval_stats.txt, logs and relevant per-episode traces;
- hardware/software profile, driver/CUDA/Isaac/MuJoCo versions, model-serving device/dtype and measured memory/latency;
- all attempted, completed, refused, unsupported, timed-out, interrupted and excluded episode counts.

Do not promote the identity receipt into a qualified HUM-OBS result until the HUM-OBS importer binds the official results to the existing typed evidence/qualification contracts. This branch intentionally does not create another result schema.

## Research comparison and next experiment

The official HUMANO README snapshot from 2026-12-14 separates Joint and Per-Suite protocols. In Joint, λ₀ reports 38.1% ID Task Avg / 22.6% OOD Avg; HEX reports 36.5% / 18.7%; GR00T N1.7 reports 19.5% / 14.1%. In Per-Suite, λ₀ reports 16.8% / 11.7%, while CHAMP reports 33.4% / 19.4% and GR00T N1.7 27.8% / 19.3%. These are source-reported leaderboard values, not reproduced by this adapter. Do not rank Per-Suite against Joint or conflate task and suite averages.

The Joint average also hides capability-specific tradeoffs: HEX exceeds λ₀ in the Object and Goal task averages and in Language OOD, while λ₀ exceeds HEX on the Joint ID Task Avg and Joint OOD Avg. This is exactly why the Observatory should preserve per-suite/per-shift scores rather than collapse performance to one rank.

After the external λ₀/HUMANO policy path is reproducible, run a matched comparison with exactly the same model checkpoint, controller, prompts, observations, episode seeds and task budgets:

- B0: λ₀ policy + official HUMANO controller, no Symthaea observation integration.
- B1: same λ₀ policy/controller + Symthaea read-only observation/evidence capture. Action bytes must be identical to B0; there is no policy or controller mutation.
- B2: B1 + typed residual/capability evidence, only when the relevant HUM-OBS foundation has landed on the base branch.
- B3: bounded active-observation proposals, accepted only if they do not alter actuation authority and any observation budget is predeclared.

The first success criterion is non-inferiority on official HUMANO success (proposed margin: no more than 1 percentage point loss with paired episode analysis) and no increase in fall/wall-collision failures. The intended differentiation is separate improvement in calibrated uncertainty, detection of recoverable faults, recovery outcomes, abstention correctness, evidence completeness, operator interventions and p50/p95 full-loop latency. These are distinct score planes; no weighted humanoid score is created. The numerical targets are proposals to preregister, not demonstrated results.

## Local validation status

The adapter's deterministic unit tests exercise the protocol and fail-closed boundaries with a mocked Lambda0 service. No model checkpoint was downloaded or loaded, no external server or simulator was started, and no official HUMANO episode was run in this source tranche. Python compilation and unit tests are separate from GitHub Actions; they do not imply a CI pass or benchmark reproduction.
