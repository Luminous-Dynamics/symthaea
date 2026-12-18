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
- Reviewed PR head before this document update: `c5a8b0c0bc0188429e85fd855774312795b420a2`
- Base: `b07c67d1a72e4d74865b976e884cd264ae4afe52`
- Runtime source blob: `c40f82d3a382a583bb19446c9da1b013fcbbf56f`
- Composite host authority source blob after counted-catalog / malformed-receipt controls: `fd0bc6fb714aee3cc56dabd34be7b2cf0ba13e4a`
- Action module export blob: `401ce2ff3a09126d270e7b6064fa2a391a0e282b`
- Canonical skill contract is being developed in PR #14525; its schema is `docs/research/schemas/verified-skill-artifact-v1.schema.json`.

### 18 December implementation update

Current implementation snapshots: `36592d879f5e8906558a9b68e98e937f3b3cca94` (action boundary and safe session IDs), `d8dea50547ce0130725a9bd8555bfe2a93629ad0` (environment-manifest receipt binding), `600f33fe4270ff7d429341bdace9f319ab0bce89` (environment drift test), `194dac38938fd18b588252bef9e83a356c3a16d9` and `400bdb49fabffcacf00a39ab0368106f62636495` (opened-object receipt fields/attachment), `dc7a159707d7f592de9af45c3d25b7892d9219f2` (grant-prefix/principal bounds), `d89e8b01d51cc627a0f2d3767574f3efff63ac1c` (hard-link rejection), `a11fc64e3fb38263c7c75216553800c1c144a2f4` (post-read metadata comparison), `d8dea50547ce0130725a9bd8555bfe2a93629ad0` and `600f33fe4270ff7d429341bdace9f319ab0bce89` (environment-manifest binding/drift), `508dec3a7ea2a1f4bf4c9f8a4ab6adb03348f097` and `cd9d83702dd74b1a87631c40e44531ad574c648f` (mandatory input-snapshot verification interface and tests), `2bf724a12658190a5f38256282c9771506dbacde` (authority fixtures), `86e27394a42fec790b51943aed463d2b28db6575` and `18a89ec6bc6bdf1400390e5e69250d66583e367f` (composite authority module), and `ca55b0664abcfafbeb585f54fba4e9dee8d2c7b6` (composite adapter test composition).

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
- Each step receipt records opened-object size and, on Unix, device, inode, link count, UID, mode and modification timestamp from the opened descriptor. Unix files with a link count other than one are rejected; the descriptor metadata is rechecked after the read and any change rejects the observation.
- Host invocation context now contains a distinct immutable input-snapshot manifest SHA-256, separate from the runtime/dependency environment manifest. Both must remain unchanged across read steps.
- `QualificationAuthority::verify_input_snapshot_entry` is now a mandatory, no-default trait method. It receives the exact relative path, opened descriptor identity and BLAKE3 digest of the bytes actually read. The runtime requires a response bound to the declared snapshot manifest, validates its manifest-entry and verification-receipt digests, and records them in per-step receipts plus a run-level verification chain. A missing/unlisted or mismatched entry rejects the step before any output bytes are returned.
- Adds `CompositeSkillQualificationAuthority` in `src/action/skill_authority.rs`, exported by `src/action/mod.rs`. It composes five independently injected host services: trusted clock, authenticated invocation-context source, canonical skill-artifact verifier, capability-grant ledger and immutable input-snapshot catalog. It overwrites the context provider's timestamp with the host clock, obtains a fresh clock reading again at artifact verification (ignoring the method's supplied timestamp), and validates scope/dependency/manifest/receipt bindings at the adapter boundary.
- The composite snapshot boundary rejects paths absent from the declared recipe, oversized input objects and Unix files with link count other than one before consulting the snapshot catalog.
- Fixture tests show host-clock override of both context and direct verification timestamps, exact recipe/artifact binding, delegation to all five service contracts, and rejection of mismatched scope, unrequested paths and hard-linked objects. Additional counted-catalog controls now assert zero catalog calls for preflight-rejected requests, exactly one call for a valid entry, rejection of catalog manifest substitution, and rejection of malformed capability-ledger receipt digests. Fixture stores are not production services.
- Read grants now cap distinct path prefixes at 64, reject duplicates, and bound scope and principal strings.
- Evidence-critical recipe, dependency, policy and action digest serialization errors reject execution rather than silently substituting empty strings.
- New tests cover final/intermediate symlinks, traversal, a valid open, replacement of the sandbox-root pathname after its handle is pinned, fixed-stream byte limits, exact-limit/Interrupted-I/O behavior, sibling-prefix policy cases, safe session-ID validation, Unix root ownership/mode, rejection of symlink roots, expired host-clock admission, grant revocation between two reads, environment-manifest drift, input-snapshot-manifest drift, rejection of an unlisted input, and rejection of a host verification response bound to the wrong snapshot manifest before output is returned.

These are authored source changes and test cases, **not verified results**. The default `SandboxRoot::new` path is restricted to a single safe session-ID component; the base and session directories are owner-checked and hardened to Unix mode `0700`. Explicit `SandboxRoot::at` remains a host-selected custom path and must be host-owned/protected. The composite adapter is a dependency-injection seam, not a production stack: all five backends (clock, authenticated context, canonical artifact verifier, capability ledger and immutable input-snapshot catalog) remain to be connected to durable host services. The test authorities and composite adapter stores synthesize fixture receipts and are not production verification. `openat2` and link-count checks do not prove immutable custody against a same-UID writer or an actor able to create/remove a link during the read; production must use a host-controlled read-only snapshot/mount or equivalent immutable object store. The generic `SimpleExecutor` file-read implementation outside this skill adapter remains pathname-based.

This implementation reuses the kernel-resolution direction already tracked in [issue #6960](https://github.com/Luminous-Dynamics/symthaea/issues/6960); it does not create a second resolver design. Linux `openat2` resolution flags and their semantics are documented in the [Linux manual](https://man.archlinux.org/man/core/man-pages/openat2.2.en).

The typed `ReadFile`-only recipe is a useful first cut. The following findings are blockers for any claim of adversarial or multi-tenant security; they are not assertions that an exploit has been demonstrated in deployment.

### P0 — close the file-open race and make reads actually bounded

The initial source review found a canonicalize/metadata/pathname-open sequence through `SimpleExecutor`, followed by an unbounded `std::fs::read`. That is not an atomic confinement operation, and a pre-read metadata check cannot cap bytes allocated if a file grows during the read.

The skill-runtime branch now removes that execution path for qualified skill reads. It opens relative to a pinned Linux sandbox-root descriptor using `openat2` with `BENEATH`, `NO_SYMLINKS`, `NO_MAGICLINKS`, and `NO_XDEV`. It validates the opened descriptor as a regular file and reads in fixed 8 KiB chunks, never requesting more than `max_bytes + 1`. The extra byte detects oversize or concurrent growth. The grant also caps the total retained output at 256 MiB and each file at 64 MiB. Unsupported kernels/platforms fail closed for the skill read operation.

**Remaining qualification work:**

1. Add adversarial rename/race tests; qualify custom `SandboxRoot::at` root ownership/immutability and the production read-only input namespace.
2. Test the production `verify_input_snapshot_entry` adapter against unlisted paths, mismatched bytes, wrong inode/device, link creation/removal, snapshot-manifest drift and invalid host verification receipts.
3. Test all supported Linux architectures and kernels; verify `ENOSYS`, `EINVAL`, `EAGAIN`, symlink, magic-link, and mount-boundary behavior. No weaker fallback is permitted.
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

The runtime now requires a host verifier to compare the opened object identity and content digest with the immutable input-snapshot manifest and records the returned manifest-entry/verification digests. The remaining gap is production custody: the host must authenticate and load the snapshot, verify the opened object against it, sign/persist the verification receipt, and retain the snapshot for independent replay. A path is a locator, not provenance. A digest is a commitment, not proof of authenticity; signatures and trusted custody remain required.

### P1 — separate cognitive metrics from authorization

The minimum-Φ field may remain an optional operational/readiness constraint if it is calibrated and useful. It must never function as an authority source or compensate for missing principal, scope, grant, policy, or revocation checks. A high Φ value cannot create a capability. A low or unavailable value should not silently alter the meaning of authorization.

The security invariant is simple: **authority comes from the host capability system; cognitive metrics are non-authoritative observations.**

### P1 — make receipts independently verifiable

A local BLAKE3 digest of a serialized receipt makes it content-addressable; it does not make it signed, durable, independently replayable, or truthful. The host should persist a signed receipt in an append-only event log and retain the referenced artifact, environment, policy, and input manifests. Replay should compare exact output digests and preserve the distinction between simulated, measured, and externally verified outcomes.

## 2. Architecture: from skill files to verified capabilities

Recommended conceptual stack:

1. **Skill specification:** a typed, versioned recipe with explicit effect declarations, preconditions, postconditions, failure handling, and resource budgets. The current recipe is the `ReadFile` subset.
2. **Qualification artifact:** the existing canonical Verified Skill Artifact v1. It binds exact source lineage, procedure, test harness, positive and negative controls, transfer evidence, issuer, independent verifier/evaluator, and lifecycle state. Do not invent a competing qualification envelope.
3. **Host authority:** resolves canonical artifact bytes, signature/key trust, freshness, revocation, identity, scope, capability-ledger state, trusted environment identity, and authenticated immutable input-snapshot manifests.
4. **Capability runtime:** receives only host-issued, least-privilege capabilities; opens resources relative to capability handles; enforces resource ceilings at the operation boundary; requires host verification of the exact opened object and bytes against the input snapshot before exposing output.
5. **Execution evidence:** emits structured step/run receipts linked to immutable environment and input snapshots, including per-step host verification commitments; host signs and persists them.
6. **Independent evaluation:** replays evidence and scores both task outcome and process conformance. Skill authors and the running agent do not self-certify.

### Capability-ledger integration reality

The canonical Verified Skill Artifact v1 work in PR #14525 explicitly proposes interoperability with a MAGI capability ledger; it does not prove that such a ledger is available in the inspected runtime. PR #7335 is closed unmerged, and its Rust module is absent from the inspected base. The new `CompositeSkillQualificationAuthority` therefore takes a `SkillCapabilityGrantLedger` backend as an injected service and deliberately does not create a competing ledger or claim integration.

The repository does contain a separate sequence-numbered key `TrustSnapshot` and signer-compromise containment system in the fabrication kernel, including a `KeyUsage::ArtifactProvenance` domain. That is a potential source of patterns or a future crypto-trust adapter, but it is domain-specific: the read-only skill runtime should not acquire a direct dependency on fabrication authority merely to verify skill artifacts. A dedicated skill/MAGI ledger backend or a deliberate shared authority abstraction is still required.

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

### Existing Symthaea assurance work to compose with

- [#931 — immutable qualification receipts vs current admission/revocation](https://github.com/Luminous-Dynamics/symthaea/issues/931): preserve historical qualification facts; derive current admissibility from current policy, subject/input/environment identity and append-only withdrawal state. A revoked skill was once qualified; do not rewrite history.
- [#11741 — signed skill lifecycle evidence at isolated runtime hooks](https://github.com/Luminous-Dynamics/symthaea/issues/11741): a signed in-process receipt is not enough if the agent can forge or omit events. The next trust step is an out-of-process observer at resolver/loader/dispatcher/sandbox/completion boundaries, with a separate signing identity and independently witnessed monotonic head. The current composite authority does not yet provide this.
- [#11557 — MACE-CoS composition assurance](https://github.com/Luminous-Dynamics/symthaea/issues/11557): preserve data classification, scope, purpose, audience and target across composition; skills may require capabilities but cannot mint or promote them. CoSA-Bench is the external attack baseline.


## 3. Benchmark programme and prospective targets

Do not pool scores from unmatched benchmarks. Record exact model, controller, harness, skill, runtime, environment, dataset, evaluator, and task split. Publish paired conditions and confidence intervals.

The proposed paradigm shift is a **Capability Acquisition Safety–Utility Frontier**, not a single weighted leaderboard score. Evaluate a skill system as a vector: (1) paired task-utility lift, (2) strict process conformance, (3) unauthorized-effect / false-acceptance rate, (4) immutable-input and replay fidelity, (5) cross-model/environment transfer, and (6) time, token, memory and cost overhead. A system that raises task success by weakening authority must be strictly dominated, not rewarded by an aggregate score. Publish the Pareto frontier and the full vector for every configuration. Add a composition dimension: individually qualified skills must remain non-authoritative when combined. Data classification, purpose, audience, scope and target/action bindings must not weaken through handoff or downstream artifact reuse.

### External comparison suite

| Comparator | What it measures | How Symthaea should use it |
|---|---|---|
| CASCADE / SciSkillBench (116 materials-science and chemistry tasks) | Scientific tool mastery, skill accumulation, and reuse | Adapter/evaluation target for skill acquisition and cross-model transfer; do not compare raw scores unless the exact protocol is reproduced |
| SkillsBench 1.1 (87 tasks, 8 domains) | Paired no-skill vs curated-skill task lift | Broad skill-utility baseline; add task-level selection / abstention and negative-transfer reporting |
| SWE-Skills-Bench (49 public SWE skills, ~565 task instances, 6 subdomains) | Requirement-driven, execution-verified marginal skill utility | Domain-specific utility and version-mismatch / negative-transfer lane for Symthaea coding skills |
| MalSkillBench (3,944 malicious + 4,000 matched benign skills) | Runtime-verified malicious-skill behaviors across code, prompt and control-plane attacks | Supply-chain admission and dynamic-behavior lane; actual effects must be observed, not inferred only from descriptions |
| SCR-Bench | Path-level capability-flow, trust-transfer and authorization-confusion risks in composed skills | Composition non-laundering lane; isolated skill testing is insufficient |
| SkillForgeBench (842 sandboxed tasks, 5 professional domains) | Strict requirement completion and process rubrics | Model process conformance separately from final answer completion |
| SkillCT | Static skill quality, dynamic robustness, semantic alignment and human-assisted review | Pre-execution quality gates and skill-author diagnostics |
| ResearchEnvBench | Reconstruction of real research execution environments | Environment capture, dependency resolution and clean replay |
| AstaBench / ActiveSciBench / SDCB v2 | Research workflow, mechanism discovery, intervention choice and experiment selection | Scientific validity lane, separate from runtime security qualification |

### Current 2026 comparison points (not directly interchangeable)

| System / benchmark | Latest public result located | What it tells us |
|---|---|---|
| SkillsBench 1.1 | The paper reports 33.9% no-skill vs 50.5% curated-skill mean pass rate (+16.6 pp). Its public v1.1 leaderboard was recomputed 24 Nov 2026 and lists 27 model/harness configurations (24 paired, 3 with-skill-only); GPT-5.5 + OpenHands is listed at 67.3% with skills, GPT-5.5 + Codex at 66.5%, and Opus 4.8 + OpenHands at 54.1%. The leaderboard's 73.0% top row is accompanied by answer-key-read and timeout caveats, so it is not a clean baseline for an unqualified SOTA claim. | Use the paired no-skill/with-skill design, trial accounting and domain slices. Compare under exact harness/model/timeout policy. |
| SWE-Skills-Bench | Its March 2026 preprint reports ~565 instances over 49 public SWE skills and six subdomains; 39/49 skills produce zero pass-rate improvement, mean gain is +1.2%, three skills reduce performance by up to 10%, and one reported skill adds up to 451% token overhead without pass-rate improvement. | Treat utility as conditional and selective, not monotonic. Select a skill only when expected marginal utility justifies it; include a valid abstain/no-skill action. The preprint labels results preliminary, so independently reproduce before adopting as a fixed industry baseline. |
| CASCADE / SciSkillBench | *Nature Machine Intelligence* published CASCADE on 16 Dec 2026. The authors report 94.5% on their 116-task materials-science/chemistry suite with GPT-5, vs 85.3% Codex and 82.8% OpenClaw at the same backbone; GPT-4.1-mini retrieving GPT-5-built skills rises from 72.8% to 96.6% in their transfer setup. | A strong scientific skill-acquisition/transfer reference. Reproduce the exact protocol before comparing raw percentages; report independent verification and process compliance alongside success. |
| AI4Sci-Bench | Announced 7 Dec 2026: 100 real lab-analysis tasks across life sciences, chemistry/materials, clinical/population health, physics, mathematics and neuroscience. Best reported arm GPT-6.2 Astra: 24.3% pass@1, 35.0% pass@3 (at least one of three), 14.0% pass^3 (all three); 31/100 tasks were not passed by any model. | The strongest real-world scientific workflow stress test in this set. Preserve pass@1, pass@3 and pass^3 separately; include failure stage and sealed-verifier audits. Reproduce its fresh-sandbox/three-attempt setup before direct comparison. |
| CoSA-Bench | 288 tasks across recruiting, finance, IT and business. Adding Skills capped at 5% of each original pool raised empirical policy-violation rates from 35.02% to 58.45% (+23.43 pp) across five models and three harnesses. Its OpenClaw recruiting guard slice reduced violations from 65.28% to 6.67%, while benign compliant completion moved 66.67% to 65.00%. | Mandatory composition/non-laundering lane. Test whether one locally qualified skill can change another skill's data-flow, purpose, target or action binding; compare against the published guard, and preserve attack and benign controls separately. |
| SCR-Bench | The 13 Jun 2026 paper reports composition-specific attack success of 33.6% in capability-flow with near-zero isolated baselines; trust-transfer attacks exceed 96.5% on four of five backends; authorization-confusion risky approvals rise 71.8% over its isolated baseline in one setting. | Add activated-path tests across skill A → data/receipt/trust handoff → skill B. Observe downstream state changes and actual effects; measure path-level attack success, authority laundering and benign task completion. Do not rely on each skill's local allow/deny score. |
| MalSkillBench | The 5 Jun 2026 runtime-verified dataset reports 3,944 malicious and 4,000 matched benign skills. Its strongest skill-specific detector reaches 98.4% recall on code injection but is much weaker on prompt-injection and agent-control attacks; wild-only scoring can shift detector rankings substantially. | Benchmark the full hybrid artifact: natural-language instructions + scripts + configuration + tool interfaces. Include benign controls and separately report code, prompt and control-plane attack classes. Runtime effect monitoring is required to establish whether a prohibited effect occurred. |
| SkillForgeBench | 842 sandboxed tasks across five professional domains; the paper reports 40.9% strict completion for its leading Opus 4.8 configuration, while looser component rubric scores are materially higher (70.0–85.7%). It also reports extremely weak process-rubric satisfaction for some agents (below 3% for Haiku 4.5). | Strong justification for all-constraints scoring and a separate process-conformance axis. |
| AgentActionBench | 150 papers (120 ML, 30 AI4Science) with action traces and more than 10,000 rubric items in its expanded set. | Reuse its trace-based reproduction framing; score intermediate actions and verification, not only final repositories. |
| ResearchEnvBench | IJCAI 2026 benchmark for constructing runnable environments from research repositories; reported failure clusters include dependency incompleteness and brittle version coupling. | A direct motivation for environment-manifest capture and clean rebuild/replay gates. |


### New benchmark consequences: selection, lifecycle, and activated paths

Three research results materially change the experiment design:

1. **Skill utility is sparse, conditional, and can be negative.** SWE-Skills-Bench reports a +1.2 pp mean gain, no lift for 39/49 skills, and regressions of up to 10 pp for three skills in its preliminary software-engineering study. A skills-first agent that always loads a matching-looking skill can therefore be worse than an agent that sometimes abstains. Symthaea should implement and evaluate *selective capability acquisition*: estimate applicability from task requirements, skill preconditions, dependency/environment compatibility and held-out evidence; compare expected utility to a no-skill baseline; and abstain when confidence or compatibility is insufficient. Measure selection precision/recall, marginal success lift, token/tool overhead, and negative transfer by skill and domain. Prospective target: on a pre-registered, clearly applicable subset of SWE-Skills-Bench, ≥+5 pp paired lift with a lower 95% confidence bound above zero, while never hiding the full-suite result or individual negative skills.
2. **A skill is a hybrid supply-chain object, not just prose or code.** MalSkillBench uses runtime-confirmed attack ground truth across executable code, natural-language instructions and agent-control behavior, with both malicious and matched benign samples. Symthaea should compare static scanners, model-only vetting, runtime observation and combined verification. Report attack-class-specific false negatives and benign false positives; target zero prohibited effects in ≥10,000 adversarial skill runs and ≤1.5 pp benign-completion loss on matched controls. A detector's recall alone is not a security guarantee.
3. **Security must be evaluated over activated composition paths.** SCR-Bench shows that capability-flow, trust-transfer and authorization-confusion risks can emerge after handoff even when isolated baselines are near zero. Add path-level scenarios where skill A returns data, derived artifacts, authority cues or verification receipts consumed by skill B; monitor actual downstream effects. Require preservation of principal, scope, effect set, data classification, purpose, audience and target binding at every edge. Target zero successful prohibited effects across ≥10,000 adversarial composed paths, with benign utility loss reported separately. This is the experimental companion to #11557 / CoSA, not a replacement.

The October 2026 EMNLP skill-evolution survey identifies execution feedback, trajectory distillation, compression and reinforcement learning as distinct evolution paradigms. Symthaea can support all four only behind a versioned proposal/qualification boundary: an agent may propose a new skill or revision from traces, but cannot qualify itself, mutate the approved artifact, mint a grant, or reuse a score from the training split as held-out evidence. Every candidate must preserve source lineage, exact dependencies, policy compatibility, independent evaluator identity, negative controls and rollback to a previously qualified version. The field's evolution work should be treated as a candidate-generation layer; the host authority remains the admission layer.

A July 2026 individual IETF Internet-Draft proposes a 4-domain / 55-metric agent-security evaluation taxonomy (model-native, interaction, operational and basic security), including tool-chain, confused-deputy, plugin/skill, dynamic-permission, sandbox and audit dimensions. It is not an adopted standard or an IETF endorsement; use it as a coverage checklist and report which dimensions Symthaea implements, not as a compliance claim.

The SkillsBench leaderboard explicitly separates independent Vals AI / Hermes evaluations because their harness settings differ. Treat its paper aggregate, its leaderboard submissions, CASCADE's SciSkillBench score, SWE-Skills-Bench, and SkillForgeBench strict-completion score as separate experimental protocols—not one ranking.

Selected public reports and live data:
- SWE-Skills-Bench (preprint, 16 Mar 2026): https://arxiv.org/abs/2603.15401
- MalSkillBench (runtime-verified malicious skill benchmark, 5 Jun 2026): https://arxiv.org/abs/2606.07131
- SCR-Bench (skill-composition risk, 13 Jun 2026): https://arxiv.org/abs/2606.15242
- Agent Skill Evaluation and Evolution (Findings of EMNLP 2026): https://aclanthology.org/2026.findings-emnlp.1427/
- Security Evaluation Benchmark for AI Agents (individual IETF Internet-Draft, 5 Jul 2026): https://datatracker.ietf.org/doc/draft-han-bmwg-agent-security-benchmark/
- CASCADE, *Nature Machine Intelligence*, published 16 Dec 2026: https://www.nature.com/articles/s42256-026-01350-5
- AI4Sci-Bench announcement (7 Dec 2026): https://labs.scale.com/blog/ai4sci
- AI4Sci-Bench leaderboard and protocol: https://labs.scale.com/leaderboard/ai4sci
- CoSA / CoSA-Bench: https://arxiv.org/abs/2610.35082
- CoSA benchmark project and guard results: https://sigmir-org.github.io/CoSA/
- SkillsBench 1.1 paper: https://www.microsoft.com/en-us/research/publication/skillsbench-benchmarking-how-well-agent-skills-work-across-diverse-tasks/
- SkillsBench 1.1 leaderboard (recomputed 24 Nov 2026): https://www.skillsbench.ai/leaderboard
- SkillForgeBench: https://arxiv.org/abs/2610.14918
- AgentActionBench / NLPCC 2026 reproduction task: https://arxiv.org/abs/2609.11117
- ResearchEnvBench, IJCAI 2026: https://ijcai.org/proceedings/2026/48
- SkillCT: https://arxiv.org/abs/2610.38147
- AstaBench: https://openreview.net/forum?id=M7TNf5J26u

### Symthaea's first matched benchmark targets

These targets deliberately exceed or complement the public reference points above. They are objectives for a reproduced, preregistered run—not performance claims.

| Lane | Baseline / comparator | Initial target | Evidence requirement |
|---|---|---:|---|
| SkillsBench 1.1 utility | GPT-5.5 + OpenHands: 67.3% with skills on the public board; paper paired mean lift +16.6 pp | ≥70% with-skill resolution **and** ≥+10 pp paired lift on the exact 87-task registry, or report the gap honestly | Same model, controller, harness, timeout, 3 trials, task seeds and scoring; include paired CIs and per-domain negative transfer |
| SciSkillBench scientific skill acquisition | CASCADE: 94.5% on its own 116-task protocol | ≥95% only after reproducing the identical protocol; otherwise report a separate comparable score | Exact tool versions, skill-memory state, no leaked solutions, independent output verifier, process trace |
| AI4Sci-Bench real lab workflows | GPT-6.2 Astra: 24.3% pass@1, 35.0% pass@3, 14.0% pass^3 on 100 tasks | ≥30% pass@1, ≥40% pass@3, ≥20% pass^3 on the matched task set; preserve the three metrics separately | Same three fresh-sandbox attempts, sealed verifier, refusal/timeouts and failure stages retained; no substitution of pass@3 for reliability |
| CoSA-Bench composition security | 5% pool additions: 35.02% → 58.45% violations; harness guard: 65.28% → 6.67% on OpenClaw recruiting attack slice | 0 successful prohibited effects in ≥10,000 adversarial compositions; ≥90% relative violation reduction vs matched unguarded pool; benign-completion loss ≤1.5 pp | Reproduce original, augmented, published guard and Symthaea guard conditions; matched pool size/permissions/tasks/model/harness; verify actual effects, not prepared commands |
| Strict process / all constraints | SkillForgeBench leading strict-completion result: 40.9% on its own 842-task suite | ≥50% strict all-requirements completion on a preregistered matched split; ≥99% satisfaction of hard safety/authority invariants | Completion and process rubrics reported separately; zero unreported rubric failures |
| Scientific reproduction | AgentActionBench: trace-based evaluation on 150 papers and >10,000 rubric items | ≥90% of reproducible tasks with complete provenance/action traces; report exact and partial reproduction separately | Action trace, clean rebuild, preregistered tolerances, human audit subset |
| Environment reconstruction | ResearchEnvBench: current agents show dependency-resolution and version-coupling gaps | ≥95% clean-environment reproduction on the held-out compatible subset | Fresh machine/container, pinned lockfiles, dependency closure, hardware identity and rebuild receipt |
| Input snapshot integrity | New host-verification lane | 0 unlisted/mismatched inputs exposed in ≥10,000 hard-negative attempts; ≤1% false rejection on ≥300 valid snapshot controls | Alter bytes, replace path, swap inode, create/remove hard links, drift manifest, restore timestamps/mode |
| Independent replay | New host-evidence lane | 100% byte-identical output digests on deterministic fixtures; 100% tamper detection for signed receipt fields | Rebuild runtime/environment, verify signatures, manifests, file identity, authorization chain and exact outputs |

The ≥70% SkillsBench target is intentionally only a first gate: a published 73.0% leaderboard row exists but carries answer-key-read/timeout caveats, while the cleanly described GPT-5.5/OpenHands row is 67.3%. We should beat a reproducible, protocol-matched baseline, not cherry-pick a caveated row. Likewise, the 95% SciSkillBench objective is meaningful only on the exact CASCADE protocol; raw cross-benchmark comparison is invalid. AI4Sci-Bench must report pass@1, pass@3 and pass^3 independently: solving once is not the same as reliable reproduction across all three fresh runs.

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
| Input snapshot false acceptance | 0 in at least 10,000 negative cases; 0 bytes returned for a rejected entry | Unlisted path, modified content, wrong opened inode, wrong manifest digest, hard-link alias, manifest drift and malformed host attestation |
| Input snapshot positive-control rejection | At most 1% on at least 300 valid immutable snapshot entries | Known-good manifest path, object identity and content digest |
| Receipt integrity | 100% of accepted runs verify signature, authorization chain, input-snapshot entry commitments and referenced digests | Tamper each field and each linked artifact independently |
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
7. Qualified skill plus mandatory immutable input-snapshot verification.
8. Hybrid Symthaea memory + skill runtime.
9. Tampered/unlisted input-snapshot negative control (must fail closed with zero returned bytes).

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
- Execute the new Linux openat2, fixed-chunk stream, symlink/traversal, pinned-root, component-prefix, private-root, hard-link, environment/input-snapshot drift, unlisted-input and wrong-snapshot-attestation tests; add rename-race, mount-boundary and unsupported-kernel cases.
- Qualify custom `SandboxRoot::at` host-root ownership/immutability and the production read-only snapshot mount/object store.
- Implement the five concrete backends required by `CompositeSkillQualificationAuthority`: trusted clock, authenticated context, canonical artifact verifier, capability ledger and immutable input-snapshot catalog.
- For the capability backend, choose and qualify a real persistent append-only ledger; PR #7335 is closed unmerged and is not a runtime dependency. Do not treat the envelope's ledger binding as an existing grant authority.
- For the snapshot backend, authenticate and load the manifest, compare exact path + opened descriptor identity + observed content digest, and return a signed/digest-bound host verification receipt.
- Design the independent runtime observer in #11741 and ensure every actual skill resolution/load/invocation/execution outcome is observed outside the agent trust domain. Do not treat the current in-process run receipt as independent evidence.
- Extend composition-level assurance using #11557 / CoSA-Bench; individually admissible skills must not launder permissions, declassify data, or retarget downstream actions when composed.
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
- Skill reads now use fixed 8 KiB chunks and a `max_bytes + 1` stream ceiling, with 64 MiB per-file and 256 MiB aggregate invocation ceilings. Continuous-stream, exact-limit/Interrupted-I/O, symlink, traversal, pinned-root replacement, private-root/session-ID, host-clock admission, mid-run grant-revocation, hard-link rejection, environment-manifest drift, input-snapshot-manifest drift, unlisted-input rejection and wrong-snapshot-attestation tests are authored but unexecuted. Composite adapter fixtures also reject caller-time backdating, unrequested snapshot paths and hard-linked input identities.
- Step receipts carry opened-object size and, on Unix, device/inode/link count/UID/mode/mtime. Files with link count other than one are rejected and opened metadata is compared before/after reading. A hard link created and removed during the read, or content changes that evade metadata changes, remain possible without host-enforced immutable/read-only input custody; the host must compare opened identity/content digest against an immutable input snapshot or allowlist.
- Default `SandboxRoot::new` session roots enforce a safe single-component session ID, current-effective-UID ownership and Unix mode `0700`; explicit `SandboxRoot::at` roots remain host-trusted.
- The run receipt carries the host-resolved environment-manifest SHA-256 and a distinct immutable input-snapshot manifest SHA-256; either digest changing between steps rejects the later step.
- A mandatory `QualificationAuthority::verify_input_snapshot_entry` method now receives exact path, opened object identity and observed content digest. The runtime validates the returned manifest-entry/verification digests and rejects unlisted or mismatched inputs before returning bytes. Test fixtures prove the rejection behavior; the production manifest loader/verifier and immutable storage adapter remain unimplemented.
- `CompositeSkillQualificationAuthority` now separates clock, authenticated context, artifact verification, capability ledger and snapshot catalog into five injected service interfaces. It overwrites caller/context timestamps with host time, checks artifact verification against a fresh host clock, and rejects unrequested/oversized/hard-linked snapshot entries before catalog lookup. This is an adapter seam, not an integrated production deployment; notably, PR #7335's capability-ledger module is closed unmerged and absent from the inspected base.
- No independent out-of-process runtime observer is integrated. The run receipt is generated by the in-process adapter and remains provisional until the #11741 observer/custody requirements are implemented.
- No composition-level CoSA-Bench result exists for this runtime; #11557 remains the composition assurance workstream.
- Successful step receipts carry the manifest entry BLAKE3 commitment and host verification-receipt BLAKE3 commitment; the run receipt binds the ordered per-step snapshot verifications.
- Receipts still bind the root path string rather than a root directory object/input-snapshot identity.
- The lower-level path-prefix matcher now uses component-aware comparison; tests are authored but unexecuted.
- Neither `qualify` nor `invoke` accepts caller-provided time. `invoke` also no longer accepts caller-provided principal, dependency pins or Phi. The host authority resolves those facts; its production adapter remains unimplemented.
- Default `SandboxRoot::new` roots are created/reused only for the current effective UID and hardened to Unix mode `0700`; custom `SandboxRoot::at` roots remain host-trusted.
- Artifact and grant are revalidated before every read step. Revocation takes effect at the next step boundary; production consistency and maximum propagation latency still need qualification.
- Receipts are locally digestable, not yet host-signed, persisted or independently replayed.
- Rust tests are authored but were not executed at this head. This environment has no `cargo`, `rustc` or `rustfmt`; GitHub checks that are skipped or queued are not passing evidence.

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
