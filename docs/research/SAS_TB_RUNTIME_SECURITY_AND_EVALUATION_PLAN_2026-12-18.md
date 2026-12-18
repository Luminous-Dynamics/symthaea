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

### 18 December implementation update

Current implementation snapshots: `36592d879f5e8906558a9b68e98e937f3b3cca94` (action boundary and safe session IDs), `d8dea50547ce0130725a9bd8555bfe2a93629ad0` (environment-manifest receipt binding), `600f33fe4270ff7d429341bdace9f319ab0bce89` (manifest-drift test), `194dac38938fd18b588252bef9e83a356c3a16d9` and `400bdb49fabffcacf00a39ab0368106f62636495` (opened-object receipt fields/attachment), `dc7a159707d7f592de9af45c3d25b7892d9219f2` (grant-prefix/principal bounds), `d89e8b01d51cc627a0f2d3767574f3efff63ac1c` (hard-link rejection), `a11fc64e3fb38263c7c75216553800c1c144a2f4` (post-read metadata comparison), and `1c6a7c290ea1fbb6b59b9511dfd8da083851103a` (bounded host-context/action digest checks).

The branch now implements the first security tranche:

- `SandboxRoot::new` accepts only a single bounded session-ID path component, creates the base/session directories with Unix mode `0700`, rejects symlink/non-directory roots and roots owned by another effective UID, then pins the Linux directory handle. Existing shared `SandboxRoot` construction remains compatible if handle pinning fails; the skill-only read API then fails closed.
- `SandboxRoot::at` remains an explicit host-selected custom root and does not impose the temporary-root ownership/mode policy; callers must ensure that root is trusted and appropriately protected.
- Skill reads use `openat2` relative to that pinned handle with `RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS | RESOLVE_NO_MAGICLINKS | RESOLVE_NO_XDEV`, plus `O_NOFOLLOW`, `O_NONBLOCK`, and `O_NOCTTY`. No pathname fallback is used by the skill runtime. Non-Linux skill reads return `Unsupported` until an equivalent implementation is qualified.
- Opened descriptors are checked to be regular files. The stream is read in fixed 8 KiB chunks and never asked for more than `max_bytes + 1`; the extra byte detects overflow or concurrent growth. The host grant is hard-capped at 64 MiB per file and 256 MiB per invocation.
- The skill runtime still validates `ActionIR` against the active `PolicyBundle`; it does not use the generic `SimpleExecutor` pathname-based `ReadFile` operation for the actual skill read.
- The lower-level string-prefix policy matcher has been changed to component-aware matching.
- Neither `qualify` nor `invoke` accepts an agent-provided timestamp. Qualification asks the host authority for `current_time_unix_ms()`; invocation resolves authenticated principal, scope, time, dependency state and Phi through the host authority, then resolves that context again and verifies the artifact/authorizes the grant before each read.
- Each completed read receipt binds principal, authorization time and the host's per-step authorization receipt. The run receipt commits to the ordered authorization receipts using a domain-separated BLAKE3 chain root.
- The host-resolved environment-manifest SHA-256 is included in the run receipt and must remain unchanged across all read steps.
- Each step receipt records opened-object size and, on Unix, device, inode, link count, UID, mode and modification timestamp from the opened descriptor. Unix files with a link count other than one are rejected; the descriptor metadata is rechecked after the read and any change rejects the observation. These fields enable host comparison with an immutable input allowlist; they do not independently prove trust.
- Read grants now cap distinct path prefixes at 64, reject duplicates, and bound scope and principal strings.
- Evidence-critical recipe, dependency and policy digest serialization errors now reject the invocation rather than silently substituting empty strings.
- New tests cover final/intermediate symlinks, traversal, a valid open, replacement of the sandbox-root pathname after its handle is pinned, fixed-stream byte limits, exact-limit/Interrupted-I/O behavior, sibling-prefix policy cases, safe session-ID validation, Unix root ownership/mode, rejection of symlink roots, expired host-clock admission, grant revocation between two reads, and environment-manifest drift between reads.

These are authored source changes and test cases, **not verified results**. The default `SandboxRoot::new` path is now restricted to a single safe session-ID component; the base and session directories are owner-checked and hardened to Unix mode `0700` before use. This reduces cross-user pre-creation and disclosure risks. Explicit `SandboxRoot::at` remains a host-selected custom path and must be host-owned/protected; pinning the resulting descriptor protects later path replacement but does not make an attacker-controlled root-selection process trustworthy. `openat2` does not prevent a same-filesystem hard link from exposing an inode through an in-root name, nor does an open descriptor make concurrently modified file contents into an immutable snapshot. The host must materialize inputs in a trusted, immutable/read-only namespace or maintain an independently verified inode/input-snapshot allowlist. The generic `SimpleExecutor` file-read implementation outside this skill adapter remains pathname-based. The `QualificationAuthority` interface is host-controlled by contract, but no production implementation is yet integrated; until then the new trust-context and revocation behavior is demonstrated only through test authorities.

This implementation reuses the kernel-resolution direction already tracked in [issue #6960](https://github.com/Luminous-Dynamics/symthaea/issues/6960); it does not create a second resolver design. Linux `openat2` resolution flags and their semantics are documented in the [Linux manual](https://man.archlinux.org/man/core/man-pages/openat2.2.en).

The typed `ReadFile`-only recipe is a useful first cut. The following findings are blockers for any claim of adversarial or multi-tenant security; they are not assertions that an exploit has been demonstrated in deployment.

### P0 — close the file-open race and make reads actually bounded

The initial source review found a canonicalize/metadata/pathname-open sequence through `SimpleExecutor`, followed by an unbounded `std::fs::read`. That is not an atomic confinement operation, and a pre-read metadata check cannot cap bytes allocated if a file grows during the read.

The skill-runtime branch now removes that execution path for qualified skill reads. It opens relative to a pinned Linux sandbox-root descriptor using `openat2` with `BENEATH`, `NO_SYMLINKS`, `NO_MAGICLINKS`, and `NO_XDEV`. It validates the opened descriptor as a regular file and reads in fixed 8 KiB chunks, never requesting more than `max_bytes + 1`. The extra byte detects oversize or concurrent growth. The grant also caps the total retained output at 256 MiB and each file at 64 MiB. Unsupported kernels/platforms fail closed for the skill read operation.

**Remaining qualification work:**

1. Add adversarial rename/race tests; qualify custom `SandboxRoot::at` root ownership/immutability and the host-side input namespace.
2. Test all supported Linux architectures and kernels; verify `ENOSYS`, `EINVAL`, `EAGAIN`, symlink, magic-link, and mount-boundary behavior. No weaker fallback is permitted.
3. Add file-object/input-snapshot identity to receipts. A pinned descriptor and byte digest improve provenance but do not prove the dataset was immutable or independently attested. Qualify the hard-link threat explicitly: `openat2` path-resolution flags do not distinguish an in-root hard link from the same inode named elsewhere on the filesystem. Use a trusted immutable input namespace or independently verified inode allowlist.
4. Keep the generic `SimpleExecutor` pathname-based read out of this skill path; do not generalize this protection to other executor callers without separate migration and tests.
5. Execute the new Rust tests and path-policy compatibility suite before treating this gate as closed.

The openat2 design follows the existing kernel path-resolution work in [issue #6960](https://github.com/Luminous-Dynamics/symthaea). Linux documents `RESOLVE_BENEATH` as preventing resolution outside the dirfd root, `RESOLVE_NO_SYMLINKS` as applying across path components, and `RESOLVE_NO_XDEV` as blocking mount-point traversal; the flags are applied together here ([openat2(2)](https://man.archlinux.org/man/core/man-pages/openat2.2.en)). The pinned `libc 0.2.186` dependency exports the Linux syscall constant used by the implementation ([libc docs](https://doc.qu1x.dev/bevy_trackball/libc/constant.SYS_openat2.html)). This is a read-only file-access boundary, not a complete process sandbox for arbitrary malicious code; untrusted executable skills will still require process/VM isolation.

### P0 — move security facts behind host-owned authorities

The first runtime API accepted `SkillInvocationV1` as a caller argument and a timestamp for admission. Both paths have been removed: `qualify` obtains admission time through the host authority's `current_time_unix_ms()`, while `invoke` asks `resolve_invocation_context` for principal, scope, time, dependency state and Phi. The runtime resolves invocation context again before every read and rejects if principal changes or scope/dependencies/Phi no longer satisfy recipe and grant.

**Remaining production requirement:** the trait is an interface and current implementations in this branch are test fixtures. The production host adapter must implement `current_time_unix_ms()` from its trusted clock, derive principal from authenticated session state, scope from the resource/capability registry, and dependency identity from an attested environment manifest / lockfile / store closure / immutable execution image. It must not populate these fields from the agent request or simply echo grant-claimed fields. The environment manifest digest must be bound to the receipt.

### P0 — make revocation semantics explicit within a multi-step run

The skill runtime now re-resolves host invocation context, re-verifies the canonical artifact, and re-authorizes the host grant before every read step. The new two-step test fixture revokes after authorizing the first read and expects the second read to be rejected. The run receipt carries each accepted step's principal, timestamp and authorization receipt, plus an ordered authorization chain root.

This establishes a **step-boundary revocation model** in the runtime contract. Revocation during an already-authorized individual read is not retroactive; the step may complete, but the next step must re-check and stop. Production semantics still depend on the host authority's revocation consistency and latency. The production adapter must define whether revocation reads are strongly consistent or bounded-stale and measure the maximum delay.

### P0 — component-aware path policy matcher (code changed; tests unexecuted)

The inherited `ensure_pattern` in `src/action/mod.rs` used string `starts_with`, allowing a prefix such as `.../inputs` to also match a sibling such as `.../inputs-private`. This PR branch now replaces that check with `Path::starts_with` over path components and adds regression tests for relative prefixes and absolute `**` subtree patterns.

This is a source-level fix, not a verified fix: the new tests have not run. Before treating the issue as closed, run them and verify compatibility across existing filesystem-policy callers, exact paths, descendants, sibling prefixes, wildcard suffixes, Unicode names, and every supported platform.

### P1 — bind receipts to actual execution state, not just a path string

The current `sandbox_root_digest` hashes the root path string. The same path can refer to different directory contents or a replaced directory over time. That is not a content identity.

Bind the receipt to:
- immutable input snapshot or dataset-manifest digest;
- dependency/environment manifest digest (the run receipt now carries the host-resolved environment-manifest SHA-256);
- opened file identity where safely available (device/inode/link count/UID/mode/mtime on Unix), plus the content digest (step receipts carry opened-object metadata and compare it before/after reading);
- policy, recipe, artifact, grant, principal, and per-step authorization digests;
- exact runtime version and platform identity.

The remaining gap is host custody: production must compare the opened object identity and content digest with an immutable input snapshot/allowlist and persist that snapshot identity with the signed receipt. A path is a locator, not provenance. A digest is a commitment, not proof of authenticity; signatures and trusted custody remain required.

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
- Execute the new Linux openat2, fixed-chunk stream, symlink/traversal, pinned-root, component-prefix, private-root and mid-run revocation tests; add rename-race, hardlink, mount-boundary and unsupported-kernel cases.
- Qualify custom `SandboxRoot::at` host-root ownership/immutability; add file-object and immutable input-snapshot identity to receipts.
- Implement the production `QualificationAuthority` using authenticated principal, trusted clock, current resource scope, attested dependency manifest, canonical artifact verifier and capability ledger.
- Measure host revocation consistency/latency; the runtime stops before the next read step after revocation is observed.
- Add tests for wrong host principal, stale clock, false dependency manifest, authority context changes and failed authorization.

### P1 — evidence and host integration
- Implement production adapter over the canonical #14525 artifact schema/lifecycle validator and trusted issuer key store.
- Integrate the current capability ledger; no ledger integration is implied by the interface.
- Bind an immutable input snapshot/environment manifest to every execution.
- Persist, sign and independently verify run receipts; add deterministic replay.
- Evidence-critical recipe, dependency and policy serialization failures now reject execution; extend the same no-silent-default rule to every evidence-bearing receipt field and host persistence adapter.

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
- Qualified skill reads now use a pinned Linux sandbox-root descriptor plus `openat2` no-symlink/no-magiclink/beneath/no-mount-crossing resolution. Non-Linux skill reads fail closed pending a qualified equivalent.
- The generic `SimpleExecutor` read path outside this skill adapter remains pathname-based; the hardening claim applies only to this adapter.
- Skill reads now use fixed 8 KiB chunks and a `max_bytes + 1` stream ceiling, with 64 MiB per-file and 256 MiB aggregate invocation ceilings. Continuous-stream, exact-limit/Interrupted-I/O, symlink, traversal, pinned-root replacement, private-root/session-ID, host-clock admission, mid-run grant-revocation, hard-link rejection and environment-manifest-drift tests are authored but unexecuted.
- Step receipts carry opened-object size and, on Unix, device/inode/link count/UID/mode/mtime. Files with link count other than one are rejected and opened metadata is compared before/after reading. A hard link created and removed during the read, or content changes that evade metadata changes, remain possible without host-enforced immutable/read-only input custody; the host must compare opened identity/content digest against an immutable input snapshot or allowlist.
- Default `SandboxRoot::new` session roots enforce a safe single-component session ID, current-effective-UID ownership and Unix mode `0700`; explicit `SandboxRoot::at` roots remain host-trusted.
- The run receipt now carries the host-resolved environment-manifest SHA-256 and the runtime rejects manifest drift between steps.
- Receipts still bind the root path string rather than a root directory object/input-snapshot identity.
- The lower-level path-prefix matcher now uses component-aware comparison; tests are authored but unexecuted.
- Neither `qualify` nor `invoke` accepts caller-provided time. `invoke` also no longer accepts caller-provided principal, dependency pins or Phi. The host authority resolves those facts; its production adapter remains unimplemented.
- Default `SandboxRoot::new` roots are created/reused only for the current effective UID and hardened to Unix mode `0700`; custom `SandboxRoot::at` roots remain host-trusted.
- Artifact and grant are revalidated before every read step. Revocation takes effect at the next step boundary; production consistency and maximum propagation latency still need qualification.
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
