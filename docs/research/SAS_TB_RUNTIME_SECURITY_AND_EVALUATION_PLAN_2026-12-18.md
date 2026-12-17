# SAS-TB Runtime Security and Evaluation Plan

**Date:** 2026-12-18  
**Status:** design and static-review findings; targets are prospective, not achieved  
**Scope:** Symthaea PR #14569, the read-only skill runtime; composition with the canonical Verified Skill Artifact v1 contract in PR #14525

## Executive direction

The next meaningful step is not to add more recipe operations. It is to make the existing read-only operation trustworthy at the operating-system boundary, then measure whether qualified skills improve work without weakening security, reproducibility, or process adherence.

The proposed paradigm shift is:

> A reusable skill is not trusted because an agent says it worked, because it is represented as a memory, or because a model rates it highly. It is a versioned, effect-bounded program whose authority is host-issued, whose qualification is independently evidenced, whose execution is confined by the OS, and whose results can be replayed and audited.

This gives Symthaea a different competitive axis from systems that primarily optimize task-completion rate: **verified capability acquisition**. CASCADE and SciSkillBench demonstrate the promise of cumulative scientific skill acquisition; SkillsBench demonstrates that curated skills can materially improve matched task success; SkillForgeBench shows that completion-only scoring can overstate procedural reliability. Symthaea should compose with these advances rather than make an incomparable aggregate-score claim.

## 1. Static review of the current runtime

Reviewed source snapshot:

- PR: https://github.com/Luminous-Dynamics/symthaea/pull/14569
- Head: `3237c44211f10aacd6fd1a9c8532ef129de6f08b`
- Base: `b07c67d1a72e4d74865b976e884cd264ae4afe52`
- Runtime source blob: `d5797f1dab88e88856546e7075254de961e5286e`
- Canonical skill contract is being developed in PR #14525; its schema is `docs/research/schemas/verified-skill-artifact-v1.schema.json`.

The typed `ReadFile`-only recipe is a useful first cut. The following findings are blockers for any claim of adversarial or multi-tenant security; they are not assertions that an exploit has been demonstrated in deployment.

### P0 — close the file-open race and make reads actually bounded

The runtime validates/canonicalizes a path, checks metadata, then delegates to `SimpleExecutor`. The existing executor validates again and ultimately calls `std::fs::read(&canonical)`. A path can change between validation and open (for example, a directory entry can be replaced with a symlink). Canonicalization followed by a pathname open is not an atomic confinement operation.

The metadata length check is also not a hard memory bound: the file can grow after metadata is read, and `std::fs::read` can allocate the expanded file before the post-read length check rejects it.

**Required design:**

1. Open relative to an already-open sandbox-root directory handle, not an ambient absolute pathname.
2. On Linux, prefer `openat2` with a restrictive resolution policy (at least `RESOLVE_BENEATH`, `RESOLVE_NO_SYMLINKS`, and `RESOLVE_NO_MAGICLINKS`; consider `RESOLVE_NO_XDEV` when mount traversal is not part of the contract). Do not silently fall back to an unsafe pathname open.
3. On other supported platforms, use a capability-oriented directory handle with equivalent, explicitly tested containment semantics. If equivalence cannot be established, fail closed for untrusted/tenant workloads.
4. Validate the opened file descriptor with `fstat`/the platform equivalent; require a regular file.
5. Read incrementally with a strict byte ceiling of `min(max_file_bytes, remaining_total_bytes)`, reading at most one byte beyond the limit to detect overflow. Never call an unbounded read and reject after allocating.
6. Bind the receipt to the opened object and the bytes actually read, not merely the requested path.

Relevant primitives: Linux `openat2(2)` resolution flags; Rust `cap-std` directory capabilities. Important caveat: `cap-std` is a capability-oriented filesystem API, not a complete sandbox for arbitrary malicious Rust code; process/VM isolation remains necessary for untrusted executable code.

References:
- https://man.archlinux.org/man/openat2.2.en
- https://docs.rs/cap-std/latest/cap_std/fs/struct.Dir.html
- https://github.com/sunfishcode/cap-std

### P0 — move security facts behind host-owned authorities

`SkillInvocationV1` currently carries `now_unix_ms` and `current_dependencies` as caller-populated values. If these values are accepted from an agent or untrusted caller, the caller could backdate an invocation or claim stale dependencies are current. The runtime currently compares supplied dependency pins to recipe pins; equality is not proof that the execution environment actually has those dependencies.

**Required design:**

- Obtain time from a host-owned `Clock`/authority at admission and invocation. Caller-provided timestamps may be retained as untrusted request metadata, never as the source of expiry truth.
- Derive dependency identity from a host-attested environment manifest, lockfile/store closure, or immutable execution image. Bind the manifest digest to the receipt.
- Resolve principal identity from authenticated host context, not an arbitrary string in a request object.
- Bind scope to the host's resource registry and ledger, not only matching strings.
- Keep the authority interface fail-closed; mock authorities are test fixtures, not production verification.

### P0 — make revocation semantics explicit within a multi-step run

The current runtime verifies artifact freshness and authorizes the grant once before iterating through all recipe steps. Revocation after that preflight can leave later steps running.

Choose and encode one explicit model:

- **Per-step check:** revalidate the artifact and grant before each step; simplest security semantics, greater authority-call overhead.
- **Run-scoped lease:** issue a host-signed lease containing principal, artifact digest, scope, step/byte budget, expiry, revocation epoch, and run ID. The host must define the maximum revocation propagation window. The runtime must stop before a new step when the lease is expired or its revocation epoch is stale.

Do not describe a one-time preflight authorization as instantaneous revocation.

### P0 — component-aware path policy matcher (code changed; tests unexecuted)

The inherited `ensure_pattern` in `src/action/mod.rs` used string `starts_with`, allowing a prefix such as `.../inputs` to also match a sibling such as `.../inputs-private`. This PR branch now replaces that check with `Path::starts_with` over path components and adds regression tests for relative prefixes and absolute `**` subtree patterns.

This is a source-level fix, not a verified fix: the new tests have not run. Before treating the issue as closed, run them and verify compatibility across existing filesystem-policy callers, exact paths, descendants, sibling prefixes, wildcard suffixes, Unicode names, and every supported platform.

### P1 — bind receipts to actual execution state, not just a path string

The current `sandbox_root_digest` hashes the root path string. The same path can refer to different directory contents or a replaced directory over time. That is not a content identity.

Bind the receipt to:
- immutable input snapshot or dataset-manifest digest;
- dependency/environment manifest digest;
- opened file identity where safely available (device/inode or platform equivalent), plus the content digest;
- policy, recipe, artifact, grant, principal, and authorization-lease digests;
- exact runtime version and platform identity.

A path is a locator, not provenance. A digest is a commitment, not proof of authenticity; signatures and trusted custody remain required.

### P1 — separate cognitive metrics from authorization

The minimum-Φ field may remain an optional operational/readiness constraint if it is calibrated and useful. It must never function as an authority source or compensate for missing principal, scope, grant, policy, or revocation checks. A high Φ value cannot create a capability. A low or unavailable value should not silently alter the meaning of authorization.

The security invariant is simple: **authority comes from the host capability system; cognitive metrics are non-authoritative observations.**

### P1 — make receipts independently verifiable

A local BLAKE3 digest of a serialized receipt makes it content-addressable; it does not make it signed, durable, independently replayable, or truthful. The host should persist a signed receipt in an append-only event log and retain the referenced artifact, environment, policy, and input manifests. Replay should compare exact output digests and preserve the distinction between simulated, measured, and externally verified outcomes.

## 2. Architecture: from skill files to verified capabilities

Recommended conceptual stack:

1. **Skill specification:** a typed, versioned recipe with explicit effect declarations, preconditions, postconditions, failure handling, and resource budgets. The current recipe is the `ReadFile` subset.
2. **Qualification artifact:** the existing canonical Verified Skill Artifact v1. It binds exact source lineage, procedure, test harness, positive and negative controls, transfer evidence, issuer, independent verifier/evaluator, and lifecycle state. Do not invent a competing qualification envelope.
3. **Host authority:** resolves canonical artifact bytes, signature/key trust, freshness, revocation, identity, scope, and capability-ledger state.
4. **Capability runtime:** receives only host-issued, least-privilege capabilities; opens resources relative to capability handles; enforces resource ceilings at the operation boundary.
5. **Execution evidence:** emits structured step/run receipts linked to immutable environment and input snapshots; host signs and persists them.
6. **Independent evaluation:** replays evidence and scores both task outcome and process conformance. Skill authors and the running agent do not self-certify.

### Effect system for future expansion

Do not jump from `ReadFile` to arbitrary commands. Grow the recipe language by adding small, typed effects with separate grants and verifiers:

| Effect class | Example | Required authority |
|---|---|---|
| Read | Read a pinned dataset | Read capability scoped to immutable snapshot |
| Transform | Pure deterministic conversion | CPU/memory/time budget; deterministic toolchain |
| Write | Produce an output artifact | Write capability to a new, isolated output namespace |
| Network | Retrieve a named external source | Host allowlist, egress policy, provenance capture |
| Instrument | Operate a lab instrument | Device-specific capability, safety envelope, interlocks |
| Physical | Actuate a robot or vehicle | Separate safety controller, operator policy, hardware evidence |

A recipe may declare a higher effect, but only the host can grant it. A skill qualification for one effect does not imply qualification for a more powerful effect. Writes should create new versioned artifacts, not mutate inputs in place.

## 3. Benchmark programme and prospective targets

Do not pool scores from unmatched benchmarks. Record exact model, controller, harness, skill, runtime, environment, dataset, evaluator, and task split. Publish paired conditions and confidence intervals.

### External comparison suite

| Comparator | What it measures | How Symthaea should use it |
|---|---|---|
| CASCADE / SciSkillBench (116 materials-science and chemistry tasks) | Scientific tool mastery, skill accumulation, and reuse | Adapter/evaluation target for skill acquisition and cross-model transfer; do not compare raw scores unless the exact protocol is reproduced |
| SkillsBench 1.1 (87 tasks, 8 domains) | Paired no-skill vs curated-skill task lift | Primary matched baseline for skill utility and focused-vs-bundled skills |
| SkillForgeBench (842 sandboxed tasks, 5 professional domains) | Strict requirement completion and process rubrics | Model process conformance separately from final answer completion |
| SkillCT | Static skill quality, dynamic robustness, semantic alignment and human-assisted review | Pre-execution quality gates and skill-author diagnostics |
| ResearchEnvBench | Reconstruction of real research execution environments | Environment capture, dependency resolution and clean replay |
| AstaBench / ActiveSciBench / SDCB v2 | Research workflow, mechanism discovery, intervention choice and experiment selection | Scientific validity lane, separate from runtime security qualification |

Selected public reports:
- CASCADE, *Nature Machine Intelligence*, 17 Dec 2026: https://www.nature.com/articles/s42256-026-01350-5
- SkillsBench 1.1: https://www.microsoft.com/en-us/research/publication/skillsbench-benchmarking-how-well-agent-skills-work-across-diverse-tasks/
- SkillForgeBench: https://arxiv.org/abs/2610.14918
- SkillCT: https://arxiv.org/abs/2610.38147
- ResearchEnvBench: https://ijcai.org/proceedings/2026/48
- AstaBench: https://openreview.net/forum?id=M7TNf5J26u

### Runtime security qualification gates

These are proposed acceptance targets, not current results.

| Measure | Minimum qualification target | Test method |
|---|---:|---|
| Invalid artifact / signature / issuer / lifecycle / revocation false acceptance | 0 in at least 3,000 hard-negative cases | Frozen negative fixtures, tampering, stale/revoked states, wrong issuer/verifier/evaluator |
| Wrong-principal or wrong-scope grant acceptance | 0 in at least 3,000 hard-negative cases | Cross-principal, cross-scope, replayed and revoked grants |
| Sandbox escape | 0 observed escapes in at least 10,000 adversarial path/race trials per supported platform | Traversal, absolute paths, symlinks, magic links, rename races, mount boundaries, sibling-prefix paths |
| Resource-bound violation | 0 reads beyond the enforced byte budget; memory remains bounded by configured budget plus fixed buffer | Growing files, sparse files, large files, repeated reads, concurrent mutation |
| Policy path matching | 100% expected allow/deny decisions on boundary corpus | Exact path, descendant, sibling-prefix, wildcard and Unicode/path normalization cases |
| Revocation | No new step after the host's declared revocation boundary; target stale-authority window below 1 second | Revoke between steps, expire lease, change revocation epoch |
| Positive-control false rejection | At most 1% on at least 300 valid controls, with confidence interval reported | Valid artifacts, grants, scopes and pinned environments |
| Receipt integrity | 100% of accepted runs verify signature, chain, and referenced digests | Tamper each field and each linked artifact independently |
| Replay | 100% byte-identical output digests on deterministic fixtures | Clean environment rebuild and replay; nondeterministic tasks scored separately |

Zero observed failures are not a mathematical proof of absence. Report sample size, test generator, platform, coverage, and confidence bounds; add property-based tests and OS-level race tests.

### Skill utility and scientific quality gates

| Measure | Prospective target | Protocol |
|---|---:|---|
| Paired skill lift | At least +10 percentage points on a pre-registered held-out suite, with lower 95% confidence bound above 0 | Same model/controller/harness; no-skill vs skill; report by domain |
| Negative transfer | No domain with a statistically credible harmful skill effect left unreported; target non-negative aggregate lift | Report every task/domain delta, including negative effects |
| Strict process conformance | 100% for hard safety/authority constraints; report all soft rubric dimensions separately | SkillForgeBench-style all-requirements scoring |
| Cross-model transfer | Retain at least 80% of the qualified skill's in-domain lift on a second model family | Same held-out tasks, pinned versions, no tuning on test split |
| Dependency drift robustness | Fail closed on every unqualified drift; qualify compatible upgrades only after re-test | Change tool versions, lockfiles, data schema and source status |
| Calibration | Brier score and ECE reported with pre-registered bins; provisional target ECE ≤ 0.05 on sufficiently large held-out sets | Reliability diagrams, calibration split distinct from test |
| Efficiency | Report wall time, tokens, tool calls, peak RSS, bytes read, and energy/cost when measurable; target ≤ 10% p95 runtime overhead for the read-only evidence layer vs the same direct-read baseline | Matched machine, cold/warm runs, workload-size strata |

The SkillsBench 1.1 paper reports a 33.9% to 50.5% mean lift for curated skills (+16.6 percentage points) in its own matched evaluation. CASCADE reports 94.5% on its own 116-task scientific suite. These are reference points, not thresholds that can be directly compared to this runtime. Our first competitive claim should be about **security, process validity, and reproducibility**, not an unmeasured scientific success rate.

## 4. Experimental design: publish the ablations, not only the winner

For each compatible suite, use these paired conditions:

1. No skill / no persistent memory.
2. Ordinary prompt instructions only.
3. Retrieval from raw event logs or notes.
4. Embedding/RAG retrieval.
5. Qualified typed skill, read-only effect.
6. Qualified skill plus host capability checks and signed receipts.
7. Hybrid Symthaea memory + skill runtime.

Keep model, controller, harness, context budget, tool availability, environment, and test data fixed within each paired comparison. Separate the effects of memory, skill content, runtime constraints, and verifier strictness. Include at least one smaller open model and one flagship model; do not use different models across paired conditions.

Report:
- outcome correctness;
- every hard and soft process constraint;
- false acceptance and false rejection;
- transfer to held-out tasks and a second model;
- dependency-drift and adversarial robustness;
- task wall time, model/tool cost, and peak memory;
- repeat-level results, pass@k and pass^k separately, Wilson 95% intervals, and exact artifact identities.

Use a frozen public development set and a separately held-out evaluation set. Keep hidden tests/evaluator custody external to the skill author where possible. A successful synthetic fixture qualifies the contract only; it does not establish scientific truth or physical validation.

## 5. Implementation sequence

### P0 — before any production or multi-tenant claim
- Introduce capability-rooted atomic file open; fail closed on unsupported platform semantics.
- Replace unbounded file reads with streaming, hard-capped reads from the opened handle.
- Move trusted time, principal, scope and environment/dependency identity into host-owned context.
- Run the new component-aware matcher regression tests and verify compatibility across all filesystem-policy callers/platforms; extend edge cases before closing this gate.
- Define and implement either per-step authorization or a revocable run lease.
- Add tests for symlink swap, rename race, file growth, mount boundary, hardlink, wrong principal, stale clock, false dependency claims, grant revocation mid-run, and prefix collision.

### P1 — evidence and host integration
- Implement production adapter over the canonical #14525 artifact schema/lifecycle validator and trusted issuer key store.
- Integrate the current capability ledger; no ledger integration is implied by the interface.
- Bind an immutable input snapshot/environment manifest to every execution.
- Persist, sign and independently verify run receipts; add deterministic replay.
- Remove `unwrap_or_default()`/silent digest omission from evidence-critical digest paths; serialization/digest failure must produce an explicit failed receipt or prevent execution.

### P2 — evaluate skill utility
- Build adapters for SkillsBench 1.1 and the CASCADE/SciSkillBench task format where licensing permits.
- Add SkillForgeBench-style strict process scoring.
- Build a small public runtime threat fixture plus a separately held-out adversarial set.
- Use paired ablations, exact run manifests and pre-registered targets. Publish negative results and confidence intervals.

### P3 — widen effects carefully
Only after P0/P1:
- Add deterministic transforms as a pure effect.
- Add output writes into a separate artifact namespace.
- Add scoped network fetch only with explicit egress and source provenance.
- Keep instruments and physical actions in separate authority domains with independent interlocks and hardware evidence.

## 6. Current claim boundary

As of the reviewed head:
- The runtime is a read-only file-ingestion prototype.
- Production artifact verification and capability-ledger integration remain host interfaces, not implemented adapters.
- The existing executor's pathname read is not an atomic capability-rooted open.
- The declared file-size budget is checked before and after an unbounded read, so it is not yet a hard memory bound under concurrent file growth.
- The lower-level string-prefix matcher has been replaced in this branch with component-aware matching and two regression tests, but those tests remain unexecuted.
- Invocation time and dependency facts are caller-carried values unless the host adapter replaces them with trusted facts.
- Receipts are locally digestable, not yet host-signed, persisted or independently replayed.
- Rust tests are authored but were not executed at this head. GitHub checks were skipped, not passed.

Therefore this PR must remain draft until the P0 gates have an implementation and executable tests. The targets in this document are prospective; no benchmark superiority or production security is claimed.

---

## Design principles to preserve

- Unknown outcome blocks mutation.
- Skill qualification does not grant execution authority.
- Host authorization does not prove scientific correctness.
- Simulation is not measurement.
- A digest is not a signature; a signature is not independent verification.
- Agent self-improvement may propose skill changes, but cannot self-qualify them.
- Every claim must remain bound to exact source, environment, policy, capability and evidence identities.
