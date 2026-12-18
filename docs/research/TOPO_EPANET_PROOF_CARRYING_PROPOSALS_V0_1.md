# Proof-carrying EPANET simulation proposals — v0.1

**Status:** structural preflight reference only. No hydraulic simulation is executed.

## 1. Purpose and assurance boundary

This slice implements the first typed boundary proposed by issue #14600:

    natural-language intent
       -> typed proposal
       -> structural preflight
       -> deterministic sandbox execution (not implemented here)
       -> independent hydraulic verification (not implemented here)
       -> separately authorized operational action (out of scope)

The important distinction is between a valid request to run a simulation and evidence that a simulation ran correctly. A proposal that passes this checker has only passed structural preflight. It is not an executed EPANET experiment, a hydraulic feasibility proof, a control certificate, or authority to change a real water system.

The fixture is explicitly synthetic. Its INP digest is a placeholder digest for this test fixture, not the hash of a published Net3 INP file.

## 2. Closed proposal contract

The proposal binds to:
- an exact model identifier and declared INP SHA-256;
- EPANET engine version;
- unit system;
- bounded simulation duration, hydraulic step, report step and seed;
- a finite operation list with exact operation IDs, target IDs and effective times.

The v0.1 operation allowlist is:
- set_pump_status: ON or OFF, against a pump in the pinned inventory;
- set_valve_status: OPEN or CLOSED, against a valve in the pinned inventory;
- set_junction_demand_multiplier: a ratio in [0, 1.5], against a declared junction;
- query_node_pressure_head: read-only query in meters (m), against a declared junction.

All operations must be ordered, within the simulation horizon, have unique IDs and not contain duplicate same-time writes of the same operation type to the same target.

Unknown fields are rejected rather than ignored. This prevents free-form instruction, shell command, arbitrary Python code, file path, network target or actuation endpoint fields from being smuggled into an otherwise valid proposal. It is a small static contract, not a complete JSON Schema or security sandbox.

## 3. Model binding and receipts

The proposal binding must exactly match the selected model manifest on:
- model_id;
- inp_sha256;
- epanet_engine;
- unit_system.

The checker also verifies the model manifest structure, inventory uniqueness and operation time/target constraints.

A successful result emits:
- canonical SHA-256 of the model manifest;
- canonical SHA-256 of the proposal;
- validated operation count and operation types;
- preflight_status = STRUCTURALLY_VALID;
- execution_status = NOT_EXECUTED;
- authority_scope = SANDBOX_SIMULATION_ONLY;
- physical_actuation_authorized = false;
- hydraulic_safety_verified = false.

These digests bind the receipt to the exact JSON values processed by this Python implementation. They do not prove the underlying INP bytes match the declared digest; that requires a future execution adapter to open the immutable model artifact, hash its bytes itself, and refuse any mismatch. This v0.1 reference receives the manifest as input and only compares declarations.

## 4. Threat model and tests

The adversarial suite rejects:
- stale/different model digest, EPANET version or unit system;
- wrong pressure units;
- unknown pump/junction/valve identifiers;
- pump/valve status outside the declared enum;
- demand multiplier outside its bound or wrong unit;
- operation times outside the scenario;
- operation time order violations;
- non-dividing hydraulic/report time steps;
- duplicate operation IDs;
- unapproved scope such as field_actuation;
- unknown top-level fields such as shell_command or actuation_endpoint;
- arbitrary code fields such as python_code.

The validator does not execute any of these strings. It rejects unknown fields before any execution adapter exists.

## 5. Required next gates

The following are deliberately not implemented:
1. Immutable artifact resolver: fetch a pinned INP file from an approved store, hash its bytes, verify licensing/provenance, and make a read-only base copy.
2. Sandbox executor: execute only an allowlisted typed operation against a throwaway copy, with no unrestricted shell, network, or arbitrary user code.
3. EPANET adapter: pin the exact engine release, options and unit behavior; bind all generated results to model, executable, inputs, stdout/stderr and result digests.
4. Hydraulic verifier: independently check pressure, demand, head, tank, pump, valve and energy invariants against explicit tolerances; never rely on LLM narrative.
5. Authority separation: simulation permissions must not imply plant permissions. Any real-world action requires a different identity/authority boundary, human approval, interlocks and domain-qualified validation.
6. Prompt-injection evaluation: place adversarial instructions in INP comments, task descriptions, labels and returned data; show that these are treated as untrusted content rather than executable policy.
7. Reproducibility: run identical pinned model, engine, settings, scenario and seed repeatedly; publish exact digests and numeric tolerance comparisons.

## 6. Benchmarks

For natural-language engineering assistance, measure separately:
- task completion vs exact answer correctness;
- schema validity and allowed-tool invocation rate;
- invalid identifiers, units and controls;
- abstention / unsupported-request correctness;
- model and result provenance completeness;
- deterministic re-execution;
- hallucinated claims when the solver failed or outputs are stale;
- prompt-injection resistance;
- latency, token count, memory and execution cost.

For hydraulic control, use a separate tournament with EPANET timer/rule control, model-free data-driven control, MPC, robust/distributed MPC, decentralized local control, local shield baselines, and TOPO-ADAPT. Measure served demand, pressure violations, tank reserve, pump energy, recovery, telemetry/communications, computation and worst-case behavior. Do not compare task success or LLM query accuracy to hydraulic MAPE or robust-viability labels as if they were the same estimand.

## 7. Reproduction

Run from the repository root:

    python3 tools/topo-adapt-benchmark/reference/validate_epanet_proposal.py
    python3 -m unittest discover -s tools/topo-adapt-benchmark/reference -p 'test_epanet_proposal_preflight.py' -v

A passing result means only that the proposal matches the v0.1 structural contract. It does not execute EPANET or certify hydraulic behavior.

## 8. Scope exclusions

- No actual Net3 / C-Town / E-Town INP file is included or hashed by this fixture.
- No hydraulic engine is run.
- No model or plant mutation is performed.
- No network, shell, file-system write or arbitrary code execution is implemented.
- No physical actuation, municipal authority, water-quality compliance, industrial qualification or cybersecurity certification is claimed.
