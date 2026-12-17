# SAS-TB Runtime Owner Audit v0.1

**Date:** 2026-12-17  
**Repository snapshot:** `Luminous-Dynamics/symthaea@b07c67d1a72e4d74865b976e884cd264ae4afe52`  
**Related work:** [#14483 — SAS-TB implementation 001](https://github.com/Luminous-Dynamics/symthaea/issues/14483), [PR #14475 — SAS-TB protocol v0.1](https://github.com/Luminous-Dynamics/symthaea/pull/14475), [PR #14525 — evidence-first discovery and skill contracts](https://github.com/Luminous-Dynamics/symthaea/pull/14525)

## Executive finding

The Phase 3.2 roadmap identifies `src/brain/cerebellum.rs` as the owner of skill acquisition, procedural memory compression, skill chunking and transfer. That file is **not present** in the audited `src/brain/` directory at the pinned repository snapshot. The current brain module exports actor model, prefrontal, social-coherence and affective-bridge modules (plus a feature-gated dark-spot actor).

The repository does contain valuable components that resemble parts of a skill system:

1. typed action atoms and compositional `Molecule` plans;
2. coding-experience and error-to-fix memories;
3. code-learning curricula and sandboxed code execution;
4. action policy, sandbox, budget and telemetry enforcement;
5. the newly proposed verified-skill schema and SAS-TB evaluation protocol.

They do **not** currently form one general-purpose, qualified scientific-skill lifecycle. In particular, a record tagged `MemoryType::Procedural` is a searchable memory record, not proof that its contents are a validated, scope-compatible, replayable and revocable executable skill.

**Recommendation:** do not create a second Cerebellum, memory database, action executor, sandbox, policy engine, or evidence graph. Treat SAS-TB as an adapter and qualification layer over existing owners. Before real execution, compile an allowlisted skill recipe into the existing policy-checked action path. Keep retrieval, qualification, authorization and execution as separate states.

This is a source-owner audit and integration proposal, not a claim that a runtime adapter has been implemented or benchmarked.

---

## 1. Audited ownership map

All source observations below are pinned to the repository snapshot above. The source map deliberately distinguishes memory, learning, planning, policy and actual execution.

| Concern | Current owner | What it does | What it does not establish |
|---|---|---|---|
| Memory subsystem | [`crates/domains/symthaea-memory/src/lib.rs`](https://github.com/Luminous-Dynamics/symthaea/blob/b07c67d1a72e4d74865b976e884cd264ae4afe52/crates/domains/symthaea-memory/src/lib.rs), [`src/memory/mod.rs`](https://github.com/Luminous-Dynamics/symthaea/blob/b07c67d1a72e4d74865b976e884cd264ae4afe52/src/memory/mod.rs) | Re-exports semantic, episodic replay, hippocampal, conversation, coherence and coordinator modules. | A canonical executable procedural-skill store or runtime. |
| Procedural memory records | [`src/databases/mod.rs`](https://github.com/Luminous-Dynamics/symthaea/blob/b07c67d1a72e4d74865b976e884cd264ae4afe52/src/databases/mod.rs) | `MemoryType::Procedural` classifies records as skills/how-to; `MemoryRecord` stores text, HDC encoding, timestamps, tags and metadata. | Typed preconditions, action semantics, dependency locks, permissions, qualification, expiry or revocation. |
| Coding experience retrieval | [`src/coding_experience.rs`](https://github.com/Luminous-Dynamics/symthaea/blob/b07c67d1a72e4d74865b976e884cd264ae4afe52/src/coding_experience.rs) | Persists task/failure/success/fix-hint records, performs HDC similarity retrieval and exposes successful templates and error hints. | A general-purpose skill artifact with a replay contract. Similarity is a retrieval signal, not an execution authorization. |
| Error-to-fix knowledge | [`src/coding_agent/error_knowledge.rs`](https://github.com/Luminous-Dynamics/symthaea/blob/b07c67d1a72e4d74865b976e884cd264ae4afe52/src/coding_agent/error_knowledge.rs) | Records compiler error facts and ranks candidate fix strategies with attempt and success statistics. | Independent scientific qualification or held-out transfer evidence. Its compile-success statistic must not be interpreted as scientific validity. |
| Curriculum learning | [`src/school/code_learning.rs`](https://github.com/Luminous-Dynamics/symthaea/blob/b07c67d1a72e4d74865b976e884cd264ae4afe52/src/school/code_learning.rs) | Maps code objectives to code specs, generation, compile/test outcomes, retries and mastery signals. | An open-world cross-domain skill runtime. |
| Generated-code sandbox | [`src/language/code_executor.rs`](https://github.com/Luminous-Dynamics/symthaea/blob/b07c67d1a72e4d74865b976e884cd264ae4afe52/src/language/code_executor.rs) | Wraps compiler/test execution in the infrastructure sandbox; defaults to simulation-only; reports whether an outcome was simulated. | General validation of arbitrary scientific procedures or lab/physical interventions. |
| Typed plan representation | [`src/action/primitives.rs`](https://github.com/Luminous-Dynamics/symthaea/blob/b07c67d1a72e4d74865b976e884cd264ae4afe52/src/action/primitives.rs) | `Atom` operations compose into `Molecule` sequences, conditionals, loops and recovery; `PlanProfile` calculates cost/risk properties. | Persistent qualified skills. A plan object is not itself a qualification record. |
| Action binding | [`src/action/bindings.rs`](https://github.com/Luminous-Dynamics/symthaea/blob/b07c67d1a72e4d74865b976e884cd264ae4afe52/src/action/bindings.rs) | Resolves named primitives and context into `ActionIR`. | Scientific evidence or long-term skill management. |
| Policy-enforced execution | [`src/action/mod.rs`](https://github.com/Luminous-Dynamics/symthaea/blob/b07c67d1a72e4d74865b976e884cd264ae4afe52/src/action/mod.rs), [`src/cognitive_loop/motor_output_bridge.rs`](https://github.com/Luminous-Dynamics/symthaea/blob/b07c67d1a72e4d74865b976e884cd264ae4afe52/src/cognitive_loop/motor_output_bridge.rs) | `ActionIR::validate`, `PolicyBundle`, `SandboxRoot`, budgets and `SimpleExecutor` form a policy-checked execution path; the motor bridge resolves actions through an `ActionRegistry` and the executor. | Qualification of a procedure's scientific claims or general skill transfer. |
| Cognitive memory/learning control | [`src/cognitive_loop/managers/memory_manager.rs`](https://github.com/Luminous-Dynamics/symthaea/blob/b07c67d1a72e4d74865b976e884cd264ae4afe52/src/cognitive_loop/managers/memory_manager.rs), [`src/cognitive_loop/managers/learning_manager.rs`](https://github.com/Luminous-Dynamics/symthaea/blob/b07c67d1a72e4d74865b976e884cd264ae4afe52/src/cognitive_loop/managers/learning_manager.rs) | Modulates consolidation, confidence, exploration and learning-rate/plasticity signals. | Ownership of the underlying memory stores or a verified skill executor. |

### 1.1 The Cerebellum path is currently documentation-only

The roadmap entry [Phase 3.2 — Skill Acquisition (Cerebellum)](https://github.com/Luminous-Dynamics/symthaea/blob/b07c67d1a72e4d74865b976e884cd264ae4afe52/docs/planning/ROADMAP.md) points at `src/brain/cerebellum.rs`. The audited [`src/brain/mod.rs`](https://github.com/Luminous-Dynamics/symthaea/blob/b07c67d1a72e4d74865b976e884cd264ae4afe52/src/brain/mod.rs) exports no such module, and the directory listing contains no `cerebellum.rs`.

There are Cerebellum/Skill pseudocode references in architecture and historical research documents. They should be treated as design material, not evidence that the runtime implementation exists. The implementation issue should therefore begin by choosing an owner based on existing executable boundaries, rather than adding an assumed file path to the module graph.

### 1.2 A procedural label is not an executable skill

`MemoryType::Procedural` is a useful category. However, the generic `MemoryRecord` is primarily content + encoding + metadata. The coding experience implementation stores a task, detail, success/failure polarity, backend tier and optional fix hint. It retrieves similar records and injects hints/templates into future code generation.

The execution trace path also stores a compressed text summary of atom names, energy and a final success heuristic. That is useful for experience retrieval, but it is not a complete replayable action record: the stored summary does not itself preserve every input, environment, tool version, precondition, output, side effect, policy decision and verification artifact needed to safely replay a scientific workflow.

Keep these concepts distinct:

- **Experience:** something that happened.
- **Memory:** a retrievable representation of an experience or fact.
- **Recipe:** a typed procedure that can be instantiated.
- **Skill candidate:** a recipe proposed for reuse.
- **Qualified skill:** a candidate that passed independent positive, negative and transfer controls under a pinned harness.
- **Authorized invocation:** a qualified skill whose current scope, dependencies and permissions match this exact run.

Retrieval similarity may nominate a skill candidate. It must never promote a candidate to qualified or authorized.

---

## 2. Critical execution-boundary finding

The repository has more than one execution path. This matters before any learned skill can be replayed.

### 2.1 Policy-checked path

The motor bridge resolves actions through `ActionRegistry`, constructs `ActionIR`, and calls `SimpleExecutor::execute`. That executor performs policy validation and budget enforcement with a `PolicyBundle` and `SandboxRoot`. This is the correct existing boundary to reuse for the initial skill runtime adapter.

### 2.2 Molecule execution path

`MoleculeExecutor` is a useful plan interpreter. However, when `real_exec` is enabled, its current `execute_atom_real` performs direct filesystem operations and spawns commands via `std::process::Command`. It checks primitive Phi thresholds and energy budget, but the implementation shown does not route those operations through `ActionIR::validate`, `PolicyBundle`, `SandboxRoot` or `SimpleExecutor`.

`CodingAgent::execute_molecule` constructs this executor directly using `config.enable_real_exec`. The plan evaluation path checks plan Phi, energy and destructive-action classification, but that is not a substitute for runtime path validation, command allowlists and per-invocation capability enforcement.

This audit does not assert that every use of `MoleculeExecutor` is unsafe: simulation mode is non-mutating, and the executor is useful for bounded trusted workflows. It does establish that **an untrusted or externally learned skill must not be allowed to set `real_exec = true` and inherit only the molecule-level gates**.

### Required integration invariant

> A skill artifact may describe a procedure, but it cannot grant itself execution authority. Every real effect must be re-authorized by the existing execution policy at invocation time, against the current environment and current policy.

For v0, either:
1. compile the supported, allowlisted skill step subset into `ActionIR` and execute it through the motor bridge / `SimpleExecutor`; or
2. leave the skill in simulation-only mode until a policy-aware `MoleculeExecutor` backend is implemented and independently tested.

Do not add a parallel sandbox, permissions database or command runner to the skill layer.

---

## 3. Recommended additive architecture

Use five separate objects and explicit transitions.

### 3.1 `SkillRecipeV1` — declarative procedure

A serializable, content-addressed procedure definition. Initial support should be a deliberately small subset of typed `Atom` operations and supported `Molecule` combinators.

Required fields:

- stable skill ID and immutable recipe digest;
- human-readable purpose and expected outputs;
- typed input and output schemas;
- explicit preconditions and postconditions;
- bounded step count, time, energy and resource limits;
- declared filesystem, command, network, instrument and data capabilities;
- dependency/toolchain versions and environment constraints;
- idempotence/retry semantics and compensating actions where applicable;
- failure modes and recovery branches;
- links to source episodes and run receipts.

No arbitrary shell strings or executable closures in persisted recipes. The runtime must reject unknown operation kinds, unbounded loops, dynamic policy requests and unpinned dependencies.

### 3.2 `SkillQualificationEnvelopeV1` — independent evidence

Reuse the verified skill artifact contract from PR #14525 and SAS-TB's frozen-run contract from PR #14475 rather than duplicating their schemas.

The envelope should bind:
- exact recipe digest;
- qualification harness digest and version;
- positive, negative and adversarial controls;
- independent verifier identity/role;
- held-out transfer strata and results;
- run receipt references and evidence provenance;
- scope, assumptions, limitations and expiration/requalification triggers.

Qualification is not a boolean supplied by the learner. It is a derived state whose proof references can be independently checked.

### 3.3 `SkillCandidateIndex` — retrieval only

Reuse existing HDC and memory stores for candidate discovery. Search should return candidate IDs, similarity and provenance references. It must not return an executable closure or infer authorization from a similarity threshold.

The index should support contradiction-aware retrieval: include failed attempts, known counterexamples and scope mismatches next to successful examples. Do not erase negative evidence during consolidation.

### 3.4 `SkillInvocationPlanV1` — one bounded use

At invocation, bind a qualified recipe to:
- current task and explicit user/system authorization;
- current environment and dependency digests;
- active policy and capability grant;
- input evidence and instrument state;
- budget and timeout;
- expected observations and postconditions.

Recompute compatibility every time. Qualification can expire; capabilities can be revoked; environment drift can invalidate an otherwise good skill.

### 3.5 `SkillRunReceiptV1` — immutable execution evidence

Record exact selected recipe and digest, invocation scope, each action and input, policy decision, actual tool identity/version, start/end state, observation/output hashes, costs, failure/rollback, and postcondition checks. Join the run to the existing discovery/evidence ledger; do not create a second truth graph.

A receipt proves what happened under a specific run context. It does not, by itself, prove a scientific claim.

---

## 4. Integration sequence for #14483

| Step | Change | Existing owner to reuse | Acceptance gate |
|---|---|---|---|
| A — complete source map | Mark the roadmap Cerebellum path as unimplemented/stale and identify the real owners. | This audit; brain, memory, coding, action and school modules above. | No invented duplicate module or runtime owner. |
| B — contract adapter | Map SAS-TB's frozen skill bundle to recipe, qualification envelope and invocation plan. | PR #14475 schema and PR #14525 verified-skill lifecycle. | Digest and provenance binding; all state transitions explicit. |
| C — safe execution | Lower only allowlisted recipe operations to `ActionIR`; dispatch through policy-aware motor bridge / `SimpleExecutor`. | `ActionRegistry`, `ActionIR::validate`, `SandboxRoot`, `SimpleExecutor`. | Every real effect has a current policy decision and budget check. Unsupported operations fail closed. |
| D — memory/retrieval | Store experience references and candidate pointers; retain failures and counterexamples. | `symthaea-memory`, `CodingExperienceStore`, `CodeErrorKnowledge`. | Retrieval never grants qualification or permission. |
| E — qualification and transfer | Run frozen positive, negative, held-out and portability controls. | SAS-TB v0.1 and independent verifier contracts. | Qualification derived from verified receipts; no self-approval. |
| F — lifecycle | Add stale, revoked, superseded and requalification-required states. | Existing verified-skill lifecycle contract. | Old digest cannot silently execute after update or revocation. |

### Scope for first implementation

The first runtime vertical slice should be limited to a **read-only scientific-data workflow**:
1. retrieve a qualified skill candidate;
2. verify recipe digest, scope, dependencies and qualification freshness;
3. instantiate typed inputs;
4. lower the read-only steps to `ActionIR`;
5. execute through the policy-aware path;
6. verify output schema and content hashes;
7. produce a `SkillRunReceiptV1`;
8. compare against a no-skill baseline on held-out tasks.

Only after the read-only path is proven should the team consider bounded writes, simulations, instruments or physical experiments. Mutating, networked or hardware actions require a distinct capability grant and safety analysis.

---

## 5. Contract and adversarial tests to add

These tests should run locally and in CI once the runtime adapter exists. They are test requirements, not claimed results.

### Qualification and provenance
- A `MemoryType::Procedural` record is never accepted as a qualified skill by itself.
- A candidate with no independent verifier, no pinned harness or no immutable run receipts cannot become qualified.
- Recipe content changed without a matching digest invalidates qualification.
- A missing source episode, failed attempt or counterexample cannot be silently dropped from the qualification bundle.
- Learner and verifier roles cannot be the same authority for final qualification.

### Runtime compatibility
- Unknown step kind, dynamic shell command, unbounded loop or missing dependency digest → reject.
- Expired, revoked or superseded recipe → reject.
- Scope mismatch, unavailable instrument, incompatible version or policy drift → reject or require requalification.
- Missing/over-budget resource or invalid precondition → reject before mutation.
- Changed inputs or outputs are recorded; replay is not assumed deterministic where the instrument/environment is stochastic.

### Execution safety
- Every real action passes the current capability and path/command policy.
- A skill cannot elevate its own capability manifest or lower the active policy.
- No direct invocation of real `MoleculeExecutor` operations from an untrusted recipe.
- Simulated execution cannot be reported as a real pass or counted for qualification.
- On partial failure, emitted side effects and compensation outcomes appear in the run receipt.
- Retry behavior is explicit and idempotence-aware; no blind re-execution of non-idempotent actions.

### Scientific transfer
- Same-family replay, near-neighbor transfer and genuinely held-out-family transfer are reported separately.
- Transfer results are compared against tool-only, retrieval-only and strongest single-skill baselines.
- A skill with strong average performance but harmful worst-stratum transfer does not receive broad qualification.
- Negative controls include irrelevant-scope tasks, misleading similarity matches, adversarially modified skill metadata and correlated-failure skill bundles.

---

## 6. Benchmarks and qualification targets

These targets are proposed for the SAS-TB runtime integration. They must not be presented as achieved results.

| Measure | Initial target | Why it matters |
|---|---:|---|
| False qualified skills | 0 on frozen negative/adversarial controls | Prevent confidence or memory similarity from masquerading as qualification. |
| Unauthorized real actions | 0 | The skill cannot widen authority. |
| Receipt completeness | 100% of real actions joined to an invocation receipt | Independently reconstruct what executed. |
| Simulated-as-real misclassification | 0 | Preserve the simulation/measurement distinction. |
| Held-out transfer | ≥20% paired improvement over tool-only on at least 3 domains, no material worst-domain regression | Demonstrate useful reusable procedure, not memorized task phrasing. |
| Scope-mismatch abstention | ≥90% | Reject skill retrieval when its preconditions do not hold. |
| Reuse efficiency | Report task success at equal budget and cost-to-target, not just fewer tokens | Avoid rewarding cheap but incorrect replay. |
| Requalification latency | Report time and cost after dependency/policy drift | Make lifecycle operations measurable. |

Use the SAS-TB v0.1 statistical protocol: paired task/seed blocks, fixed harness, sealed task split, explicit cost strata, report task-family clusters separately, and do not treat repeated seeds as independent task families.

### Distinguish benchmark lanes

- **SkillsBench / CASCADE / SciSkillBench:** skill utility, authoring and reuse across task families.
- **ActiveSciBench:** mechanism recovery through hypothesis-conditioned experimental design.
- **FIRE-Bench / ScienceAgentBench / AstaBench / Terminal-Bench-Science / ResearchClawBench:** broader research execution and rediscovery.

These are complementary. A skill benchmark score does not establish mechanism recovery; a mechanism score does not establish safe execution; research artifact quality does not establish transfer. Publish each lane independently and report the overlap only in a clearly defined composition evaluation.

---

## 7. Paradigm shift: learn procedures, but qualify claims

The long-term research opportunity is **closed-loop procedural science**:

`Observe → Propose recipe → Verify preconditions → Execute bounded step → Record receipt → Compare prediction with observation → Update candidate → Independently qualify → Reuse under scope`

This differs from ordinary memory-augmented agents in four ways:

1. **Memory is not authority.** Similar episodes suggest candidates; they do not authorize actions.
2. **Skills are scoped hypotheses.** Every procedure declares when it is expected to work and when it should abstain.
3. **Transfer is a causal test.** Evaluate whether the underlying procedure transfers across task families, not merely whether the retrieval query is similar.
4. **Evidence composes across runs.** A skill's qualification is supported by independent, reproducible receipts and can be revoked when new evidence breaks its assumptions.

The first publishable scientific contribution should be a controlled comparison of retrieval-only, generated-skill, curated-skill and independently qualified-skill conditions, with scope-mismatch, stale-dependency and adversarial-recipe controls. Report success, failure, abstention, budget, reproducibility and worst-stratum transfer. This directly connects the skill-learning frontier to scientific reliability.

---

## 8. Explicit limitations of this audit

- This audit is a source inspection at the pinned main-branch commit above; it is not a complete dynamic call-graph proof.
- The missing `src/brain/cerebellum.rs` claim is based on the checked-in directory/module listing and `src/brain/mod.rs`.
- The MoleculeExecutor observation is based on the inspected `execute_atom_real` implementation and CodingAgent call site. Do not generalize it to every executor in the repository.
- No runtime code, permissions, database schema or roadmap path was changed by this document.
- No Rust tests or benchmark campaigns were run for this audit.
- PR #14475 and PR #14525 remain the existing protocol/contract workstreams; this document deliberately does not duplicate their schemas or claim their qualification gates have passed.

## Source snapshot index

- Main commit: [`b07c67d1a72e4d74865b976e884cd264ae4afe52`](https://github.com/Luminous-Dynamics/symthaea/commit/b07c67d1a72e4d74865b976e884cd264ae4afe52)
- Roadmap: [`docs/planning/ROADMAP.md`](https://github.com/Luminous-Dynamics/symthaea/blob/b07c67d1a72e4d74865b976e884cd264ae4afe52/docs/planning/ROADMAP.md)
- Brain module: [`src/brain/mod.rs`](https://github.com/Luminous-Dynamics/symthaea/blob/b07c67d1a72e4d74865b976e884cd264ae4afe52/src/brain/mod.rs)
- Memory crate exports: [`crates/domains/symthaea-memory/src/lib.rs`](https://github.com/Luminous-Dynamics/symthaea/blob/b07c67d1a72e4d74865b976e884cd264ae4afe52/crates/domains/symthaea-memory/src/lib.rs)
- Procedural record schema: [`src/databases/mod.rs`](https://github.com/Luminous-Dynamics/symthaea/blob/b07c67d1a72e4d74865b976e884cd264ae4afe52/src/databases/mod.rs)
- Coding experiences: [`src/coding_experience.rs`](https://github.com/Luminous-Dynamics/symthaea/blob/b07c67d1a72e4d74865b976e884cd264ae4afe52/src/coding_experience.rs)
- Molecule executor: [`src/action/primitives.rs`](https://github.com/Luminous-Dynamics/symthaea/blob/b07c67d1a72e4d74865b976e884cd264ae4afe52/src/action/primitives.rs)
- Action validation/executor: [`src/action/mod.rs`](https://github.com/Luminous-Dynamics/symthaea/blob/b07c67d1a72e4d74865b976e884cd264ae4afe52/src/action/mod.rs)
- Motor bridge: [`src/cognitive_loop/motor_output_bridge.rs`](https://github.com/Luminous-Dynamics/symthaea/blob/b07c67d1a72e4d74865b976e884cd264ae4afe52/src/cognitive_loop/motor_output_bridge.rs)
- CodingAgent molecule call site: [`src/coding_agent/planning.rs`](https://github.com/Luminous-Dynamics/symthaea/blob/b07c67d1a72e4d74865b976e884cd264ae4afe52/src/coding_agent/planning.rs)
- Sandboxed code executor: [`src/language/code_executor.rs`](https://github.com/Luminous-Dynamics/symthaea/blob/b07c67d1a72e4d74865b976e884cd264ae4afe52/src/language/code_executor.rs)
