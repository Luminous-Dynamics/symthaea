# CMAQ-063 — Unified qualification manifest validator

This crate provides a strict, fail-closed validator for the frozen experiment manifest used by the CMAQ cross-method qualification harness.

## Run locally

```bash
cargo test --manifest-path research/cmaq-063/Cargo.toml --locked
cargo run --manifest-path research/cmaq-063/Cargo.toml --bin validate_fixture
```

The exact-head GitHub workflow installs Rust 1.100.0, generates the lockfile, checks rustfmt, runs unit tests and strict Clippy, and validates `fixtures/minimal-smoke.json`. A smoke fixture proves schema wiring only; it is not a statistical qualification tranche.

## What is bound

The strict `CMAQ-063-MANIFEST-V1` schema binds:

- experiment ID, execution tier and independent unit;
- each arm's method family, exact code commit SHA, dependency-lock digest, runtime-environment digest, policy digest and full configuration digest;
- each scenario's null/alternative/negative-control kind, generator-code digest, exact DGP/configuration digest and optional source-data manifest digest;
- every horizon, reduced rational alpha and arm × scenario × horizon × alpha cell;
- source/common-cause block manifest digest when that is the independent unit;
- the paired-stream seed contract, with exactly `(experiment_id, scenario_id, replicate_id)` and no algorithm-arm identity.

The manifest digest is SHA-256 over the domain-separated deterministic serde representation of the full manifest. Field/array changes alter the digest. This digest is content identity, not a signature, authenticity proof or verification that the declared artifacts were actually used.

## Fail-closed rules

- Unknown JSON fields reject.
- Duplicate or malformed arm/scenario IDs, commits and artifact digests reject.
- Alpha values must be reduced rational numbers strictly between zero and one.
- Duplicate/zero horizons reject.
- Missing, duplicate, unknown or undeclared grid cells reject.
- The registered cell inventory must equal the full Cartesian product of arms × scenarios × horizons × alphas.
- Arm-coupled paired-stream seeds reject.
- Full-horizon-replicate mode cannot also declare a source-block digest; source/common-cause-block mode requires one.
- Confirmatory cells require at least 10,000 null replicates and 5,000 alternative replicates; negative controls are separately classified and do not substitute for valid-null paths.

## Validation limits

The validator checks declarations and internal consistency. It does **not** prove:
- that replicate streams are statistically independent;
- that source/common-cause blocks are correctly identified;
- that the monitor's e-factor is conditionally mean-one;
- that the declared code, lockfile, runtime or policy were actually used;
- that the scenario generator implements the named data-generating process;
- that a method is SOTA, calibrated or deployable.

Runtime adapters must produce receipts containing the actual code/configuration/lockfile/runtime digests and stream digests, then reconcile them against the validated manifest before aggregate claims are admitted.


## Paired-stream seed parity with C059

The crate exports `paired_stream_seed` / `paired_stream_seed_hex` using the exact C059 V1 domain separator, length-prefixed experiment/scenario IDs and big-endian replicate ID. The algorithm-arm identifier is structurally absent.

A known-answer test pins:
- experiment: `cmaq063-smoke`;
- scenario: `equal-conditional-iid`;
- replicate: `17`;
- SHA-256 seed: `e4d7b4df9f2e0d138388469aa46d84f7a8db56fcbc10486a0d6022a0e7f9fc3c`.

This test is intended to prevent C063 from silently drifting away from C059's matched-stream contract. The seed digest is not proof of replicate independence.


## Guarantee-class separation

Every arm declares one `guarantee_class`. All arms in one manifest must share that class; mixed classes fail closed. Supported labels are:
- `anytime_fwer`;
- `anytime_type_i`;
- `fixed_horizon_type_i`;
- `fdr`;
- `sup_fdr`;
- `eop`;
- `arl0_qcd`;
- `empirical_alert_rate`.

This prevents a leaderboard from silently treating an anytime FWER procedure, an arbitrary-stopping FDR procedure, an EOP/finite-ARL procedure, an ARL0-tuned QCD baseline and a fixed-horizon or empirical alert policy as equivalent. Run separate frozen manifests when studying different guarantee classes. The class label records the declared objective; it does not prove that the method actually meets it.


## Deterministic run-plan generation

The crate now emits one JSONL row per arm × scenario × horizon × alpha × independent replicate:

```bash
cargo run --manifest-path research/cmaq-063/Cargo.toml --bin plan_manifest -- \
  research/cmaq-063/fixtures/minimal-smoke.json cmaq-063-plan.jsonl
```

Each row carries the manifest digest, guarantee class, exact code/lockfile/runtime/policy/configuration identities, generator/DGP/source digests, horizon/alpha, replicate ID, independence-unit declaration and the exact C059 V1 stream-seed digest.

The seed key remains exactly `(experiment_id, scenario_id, replicate_id)`; algorithm arm, horizon and alpha do not enter it. This makes the same scenario/replicate stream reusable across arms and registered horizons, provided the generator consumes a common prefix consistently. If a scenario needs horizon-specific generation semantics, that distinction must be in the scenario ID/configuration and preregistered accordingly.

The JSONL writer is streaming and has a fail-closed maximum of 50 million rows. A domain-separated plan digest binds the manifest digest and every serialized row. The summary reports planned rows and the number of unique scenario/replicate seed keys. Deterministic tests verify byte-identical replay and arm-independent seed equality.

For a source/common-cause-block manifest, plan rows set `stream_seed_sha256` to null and bind the pinned source-block manifest digest instead. The plan summary reports `unique_independent_unit_keys`; it does not invent a PRNG seed for externally observed blocks. Generated full-horizon replicates receive the C059 V1 seed.


The CI smoke fixture now generates and uploads both the JSONL plan and machine-readable plan summary. This demonstrates plan construction only; it does not execute detectors or qualify their statistical behavior.


## Actual execution receipt reconciliation

The crate now provides:
- `ExecutionReceipt` and `ExecutionReceiptSummary`;
- strict, bounded JSONL reading via `read_execution_receipts_jsonl`;
- `validate_execution_receipts(manifest, plan_summary, receipts)`;
- a `validate_receipts` binary.

Example:

```bash
cargo run --manifest-path research/cmaq-063/Cargo.toml --bin validate_receipts -- \
  manifest.json plan-summary.json execution-receipts.jsonl
```

The validator regenerates the expected run-plan digest from the manifest and checks every actual receipt against:
- exact manifest and run-plan digest;
- guarantee class, code commit, dependency lockfile, runtime environment, policy and arm configuration;
- scenario generator, scenario configuration, source-data and source-block manifest digests;
- exact C059 V1 seed for generated trials (or absence of a fabricated seed for source-block replay);
- cross-arm/cross-alpha input-stream digest parity for each scenario/horizon/replicate;
- unique independent-unit identity across all arms and horizons;
- complete replicate IDs and equal replicate counts across all arms/alpha levels;
- observations consumed, first alarm sequence and the explicit execution end reason.

The end-reason field distinguishes horizon completion, immediate alarm stop, resource-budget stop, acquisition unavailability and policy quarantine. A first declaration does not necessarily mean the run stopped at that time; a multi-declaration monitor may continue observing.

The receipt JSONL reader/verifier has a v1 in-memory cap of 5,000,000 rows. The plan writer itself is streaming up to 50,000,000 rows. Larger confirmatory campaigns need a future external-sort/streaming receipt reconciler rather than increasing the in-memory cap.

A validated receipt proves internal consistency of the declared/run-reported identities. It cannot independently attest that a runtime reported truthfully, that a digest corresponds to the actual physical sensor bytes, that source blocks are statistically independent, or that the method's theorem assumptions hold. Those require independent execution attestation, data custody and proof review.


## Adaptive-acquisition receipt semantics

The run plan now declares `acquisition_mode` per arm:
- `full_stream`: the monitor consumes the complete source stream; no acquisition-selection digest is expected.
- `fixed_schedule`: the monitor consumes a preregistered fixed subset/schedule; the receipt must include an acquisition trace digest.
- `adaptive_sampling`: the monitor consumes a policy-selected subset; the receipt must include an acquisition-decision trace digest.

Each execution receipt distinguishes three data identities:
1. `source_stream_sha256`: the full common source stream before arm-specific sampling or early stopping. It must be identical across arms, alphas and horizons for the same scenario/replicate.
2. `observed_data_sha256`: the exact observations actually consumed by the monitor. This may differ between fixed/adaptive policies and is **not** forced to match across arms.
3. `acquisition_trace_sha256`: the policy-selection and action receipt digest. It is mandatory for fixed/adaptive acquisition and absent for full-stream mode.

The receipt also records the observation count, first alarm, and end reason. An acquisition outage or resource stop before the first observation may legitimately report zero consumed observations; a horizon-complete or alarm-stopped run may not. The verifier requires a stopped-at-alarm policy's first alarm to coincide with its final consumed observation, while a policy that continues monitoring after first declaration can report the first alarm separately.

The verifier now checks common source identity across horizons as well as arms. This prevents one policy/horizon from silently receiving a different source realization while preserving the same replicate ID. It intentionally does not require equal observed subsets: that would invalidate the experiment being conducted in an adaptive-acquisition benchmark.


### Global source-block independence keys

For `source_common_cause_block` designs, the independent-unit key is the pinned source-data manifest + source-block manifest + replicate/block index. It is not scenario ID + replicate ID. If several scenario definitions reuse the same physical source blocks, the plan and receipt summary count each block only once. The receipt validator requires the same canonical block ID for the same global source key and rejects a block ID reused for different replicate indices. Generated full-horizon streams continue to use scenario ID + replicate ID because their seed includes the scenario ID.

This prevents multi-scenario variants, repeated windows or alternate labels from inflating the nominal independent sample size.


## Resource receipts and SOTA comparison

Each arm pins `resource_measurement_config_sha256`; every execution receipt carries the same digest and a strict `ResourceReceipt`. The resource receipt separates:
- setup, warm-up, live and teardown wall time;
- optional CPU time, peak memory, bytes ingested and transmitted;
- optional sensor observations and wakeups;
- optional host energy and sensor energy, each paired with an explicit measurement method (`cpu_rapl`, `gpu_nvml`, `external_power_meter`, or `estimated_model`);
- named algorithm-specific work counters with explicit units (e.g. feature coordinates, kernel evaluations, KNN distance coordinates, sort comparisons, policy decisions).

Missing telemetry remains `None`, not measured zero. An energy number without its measurement method is rejected. Estimated energy remains explicitly identified as model-estimated and must not be pooled with hardware-metered energy without a separate label. Fixed/adaptive acquisition requires sensor observation and wakeup counters.

### Fair SOTA comparison protocol

Do not rank methods on a single accuracy, delay or FLOP figure. Report a Pareto surface over:
- achieved statistical error objective and its confidence bound (FWER, FDR, SupFDR, EOP, ARL0 or fixed-horizon Type-I — one declared class per leaderboard);
- event recall/power and restricted/worst-group detection delay;
- live and end-to-end latency (including setup/warm-up as a separate column);
- CPU time, peak memory, algorithm work counters and bytes;
- sensor observations, wakeups, maximum blind interval and measured energy;
- provenance completeness and replayability.

For QCD baselines, preserve each published objective: ARL0-constrained WADD/CADD is not silently scored as anytime FWER. For adaptive acquisition, compare at both matched achieved false-alarm behavior and matched sensor/resource budget. Compare the policy + evidence update pair, not just the scheduler. Where a baseline cannot support a requested guarantee, mark it incompatible rather than relabelling its empirical alert rate.

The resource receipt validates internal structure and provenance, not meter calibration or hardware truth. The resource configuration digest must bind meter model, sampling interval, calibration date, power boundary, inclusion/exclusion rules, runtime instrumentation and overhead protocol. Publish raw telemetry and meter certificates alongside aggregate results.


### Deterministic resource distributions

`validate_receipts` now emits per-arm resource distributions in its JSON summary. For each arm it reports measured/missing counts and nearest-rank p50/p95/p99/max for total wall time, live wall time, CPU time, peak memory, bytes ingested/transmitted, sensor observations and wakeups. Named work counters are grouped by name/unit and summarized the same way.

Host and sensor energy are summarized separately for each declared meter method. The method-specific missing count includes runs that used another meter method or did not report energy; it must not be read as “the hardware consumed zero.” Never merge CPU RAPL, GPU NVML, external meter and estimated-model distributions into one scalar. The arm-level resource configuration digest binds the declared instrumentation setup.

This is a distributional reporting layer, not a physical-energy certification: the raw telemetry, meter calibration/provenance and instrumentation-overhead evidence still need to accompany any claimed energy improvement.


## Adversarial integrity boundary

The crate's negative tests cover only manifest and receipt mutations. For score-gaming attacks, candidate/evaluator transcript non-anticipativity and oracle confidentiality, compose with repository owners [#10278](https://github.com/Luminous-Dynamics/symthaea/issues/10278), [#12567](https://github.com/Luminous-Dynamics/symthaea/issues/12567), and [#9437](https://github.com/Luminous-Dynamics/symthaea/issues/9437). A valid C063 receipt is not proof of process isolation or protection against all benchmark gaming.
