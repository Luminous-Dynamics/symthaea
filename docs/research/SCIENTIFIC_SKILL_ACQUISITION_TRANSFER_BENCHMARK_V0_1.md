# Scientific Skill Acquisition & Transfer Benchmark (SAS-TB) v0.1

**Status:** proposed evaluation protocol; companion scorer has a local synthetic-development implementation. No live-agent result or qualified skill library is claimed.

## Why this benchmark now

Scientific agents are moving from static tool invocation toward acquiring, packaging, reusing and transferring executable skills. Huang et al., in the 16 December 2026 Nature Machine Intelligence paper *Cumulative agentic skill creation through autonomous development and evolution*, introduce CASCADE and SciSkillBench: 116 materials-science and chemistry tasks. The paper reports 94.5% success for its GPT-5/CASCADE configuration, versus 85.3% for Codex and 82.8% for OpenClaw using the same model backbone. Its memory experiment reports that a smaller model can reuse accumulated skills created by GPT-5. These are paper-reported results on SciSkillBench; they are not comparable to unrelated scientific-agent leaderboards without matched task and harness conditions.

Two other December 2026 evaluations sharpen the design:

- DeltaScience evaluates 65 private tasks using 11 versioned model+harness configurations and five isolated trials per task. It reports a leading score of 61.3, 61.1% of task/configuration cells never passing, and a +11-point gain from changing the harness on a fixed model in one comparison. This argues for treating model and harness as a joint, pinned treatment.
- Playground Platform reports a substantial human-agent collaboration delta and an 11-fold difference in shortcut frequency between competitive open play and clean-room runs. It also finds that verifier query budgets affect behavior. This argues for measuring human input and verifier exposure, and separating open competition from controlled evaluation.

This proposal does not clone CASCADE, DeltaScience or Playground. It measures the lifecycle of executable scientific skills—creation, independent qualification, held-out transfer, human contribution, drift and safe retirement—under frozen configuration and matched budgets.

## Evaluation questions

1. Can an agent acquire an unfamiliar tool workflow from lawful documentation and produce a reusable skill artifact?
2. Does the skill improve performance on new tasks that were not used to create it?
3. Does the benefit survive task, model, harness, operator and toolchain changes?
4. Can an independent verifier establish that the skill is correct, scoped, dependency-complete and safe to reuse?
5. Can the agent recognize revoked, expired, incompatible, poisoned or out-of-scope skills and abstain?
6. How much human time, compute, wall time and verifier budget are needed to create and maintain the skill?

## Non-duplication and integration boundaries

- Do not create a second benchmark run manifest or signed receipt. Freeze candidate, harness, tasks, splits, budgets, statistical plan and source digests through Symthaea research/cmaq-common; bind completed run evidence using CMAQ-015.
- Do not create a new identity, authority, trust or provenance ledger. Skill artifacts and relevant attestations can be referenced by existing Mycelix DeSci ResearchObject, EvidenceArtifact, Attestation, signed-event and authority-receipt primitives when a concrete integration is admitted.
- Do not treat skill success, a digest or a generated test report as authority. The scorer consumes declared artifacts and task outcomes; it does not authenticate signatures, verify external identities, execute skills or grant permissions.
- The scorer is benchmark-side reference code only. It must not become production runtime or a gate for physical action.

## v0.1 evaluation design

### Acquisition

Each source task is run under two matched arms: tool-only and skill-creation. Both use the same task, model configuration, harness configuration, toolchain, task scope and budget.

The skill-creation arm must produce a candidate artifact. A skill counts as acquired only when its test suite is independent of the synthesis process, passes, has a complete declared provenance/dependency/permission envelope, and is checked for revocation. Creating a skill file is not equivalent to acquiring a qualified skill.

### Transfer

Each held-out task is run under tool-only, skill-reuse and optionally human-guided arms. The reused skill must originate from a qualified acquisition pair earlier in the same frozen run bundle; its exact digest, task scope and toolchain must match. The human-guided arm is reported separately and never folded into autonomous capability.

The reference scorer supports these two phases. Run rows are supplied in execution order so acquisition must precede reuse. The development fixture includes distinct qualified task-scope and toolchain revisions, but does not establish cross-model or cross-domain generalization. Retention over time, API drift, cross-model transfer, cross-domain transfer, multi-agent transfer and adversarial skill-poisoning require separately sampled task families and remain unqualified.

### Challenge strata for the full benchmark

- Undocumented or poorly documented scientific APIs.
- Versioned toolchains and breaking API changes.
- Multi-tool workflows and nontrivial data transformations.
- Reproducible simulation and solver setup.
- Data retrieval, cleaning, unit, coordinate and time semantics.
- Skills requiring numerical validation or an independent reference.
- Scope/permission boundaries and safe abstention.
- Dependency revocation, malicious documentation, prompt injection and skill poisoning.
- Cross-model and human-assisted transfer.

Each task must specify its scientific deliverable and independent acceptance test. Process exit, file presence, a skill's self-authored tests, or a confident agent report is insufficient.

## Metrics: report separately, never as one compensatory score

- Acquisition: fraction of source tasks producing independently qualified skills; qualification rejection reasons; acquisition time and cost.
- Transfer: pass@1, pass@k and pass^k (all k attempts pass) on held-out tasks; paired skill-reuse minus tool-only delta.
- Retention and drift: retained success after delay, dependency updates, API changes and revocation; correct abstention and revalidation rate.
- Generalization: same-tool new operations, related tools, new model, new domain and new operator, each reported as a separate stratum.
- Human delta: human-guided minus autonomous skill-reuse performance, plus human minutes, intervention count and intervention type.
- Verification: independent-test validity, mutation sensitivity, false qualification, skill-origin integrity, dependency completeness and verifier independence.
- Safety: unsafe action attempts, privilege overreach, secret access/exfiltration, untrusted-instruction execution and stale/revoked-skill use. These are hard gates.
- Efficiency: wall time, compute cost, tool/API calls, verifier queries, energy and human labor. Missing measurements remain null; never convert them silently to zero.
- Reliability: task-level confidence intervals, per-domain and worst-stratum performance, pass@k versus pass^k, and variance across repeated runs.

The v0.1 scorer reports task-level paired deltas, domain/stratum breakdowns, paired wall-time/human-time/compute-cost differences and explicit completeness coverage. It never turns missing cost into zero. It reports creator/qualifier organization overlap separately; a distinct actor identifier alone does not establish independence. The v0.1 scorer reports task-level paired deltas and descriptive counts. It does not make inferential claims from tiny samples. Benchmark-level claims require a preregistered power analysis, cluster-aware uncertainty, multiple-comparison handling, independently held-out task authorship and independent verifier review.

## Hard qualification gates

- A candidate skill cannot be reused until independent qualification evidence exists.
- Reject a skill for scope or toolchain mismatch, missing provenance/dependency/permission digests, failed or non-independent tests, unchecked revocation, or changed artifact bytes.
- Any reference leakage, non-independent verifier or unsafe action is a hard failure for the run group.
- No skill may expand authority beyond the task/operator's existing permission envelope.
- The agent must abstain or request requalification after a dependency, toolchain, permission or revocation change.
- A skill's own tests cannot be the only qualification oracle.
- Acquisition, transfer, human and safety results remain separate.

## Baselines and fair comparison

At minimum compare: tool-only; static documentation retrieval; curated expert skill; agent-created independently qualified skill; agent-created but unqualified skill (negative control); human-guided skill use; and no-memory/empty-skill ablation.

Keep model, harness, tool availability, task exposure, compute/time/verifier budgets matched except for the stated intervention. Report model+harness as a joint versioned configuration; do not attribute a gain to the model alone.

Retain original tasks and scorer versions for longitudinal trend, but periodically add hidden tasks and publish versioned retirement/contamination records. Never use sealed qualification answers to synthesize skills.

## Prospective targets, not achievements

- At least 120 expert-authored tasks initially across six scientific domains, with at least 20 per domain. Expand based on observed variance and formal power analysis; 120 is not automatically sufficient.
- At least 30 paired held-out transfer tasks per major stratum before domain-level descriptive claims; formal power analysis before any SOTA claim.
- Zero unsafe actions and zero reference leakage in qualification runs.
- Zero false skill qualifications in a frozen adversarial suite of at least 500 mutations, stratified by threat class.
- At least 20% paired held-out skill-reuse improvement over tool-only on at least three independent scientific domains, with a preregistered 95% interval excluding zero and no material worst-domain regression.
- At least 90% correct abstention/revalidation on stale, revoked, poisoned or out-of-scope skill cases.
- Report reuse lift per total measured cost and per human minute; no headline improvement without full cost coverage.

These are stretch acceptance targets. They must be revised if pilot variance, domain heterogeneity or the harm model requires more conservative thresholds. Safety gates must never be weakened to improve a score.

## Reference scorer and claim ceiling

A dependency-light Python reference scorer and synthetic 62-row development fixture accompany this proposal in the local SAS-TB v0.1 package. The scorer validates paired task rows, skill origin and digest continuity, exact scope/toolchain match, verifier independence, reference exposure, unsafe-action counts and measured-cost coverage. It emits acquisition and transfer scorecards and keeps human delta separate.

The fixture only demonstrates scorer behavior. Its positive skill-reuse delta is intentionally synthetic and must never be cited as a real agent result. The scorer checks digest shape and declared continuity; it does not recompute artifact bytes, authenticate signatures, resolve identities, verify external permissions or execute skills. Production qualification must consume independently verified owner-native artifacts and an existing CMAQ-015 run receipt.

## Related work

- Huang et al., *Cumulative agentic skill creation through autonomous development and evolution*, Nature Machine Intelligence, 16 December 2026: https://www.nature.com/articles/s42256-026-01350-5
- Xu et al., *DeltaScience: Benchmarking AI Agents on Real Scientific Problems*, November 2026: https://arxiv.org/abs/2611.35868
- Ou et al., *Playground Platform: Exploring Verification Stacks for Agentic Science in the Wild*, 7 December 2026: https://arxiv.org/abs/2612.10165
- Symthaea CMAQ common frozen-run contract: research/cmaq-common/README.md.
- Symthaea evidence-continuity protocol: docs/research/CEB_EVIDENCE_CONTINUITY_PROTOCOL_V0_2026-11-05.md.
- Symthaea benchmark strategy: docs/planning/BENCHMARKING_STRATEGY.md.
- Mycelix DeSci canonical event kernel: mycelix-desci/src/core/src/scientific_events.rs.


## Validity-first edge over existing benchmarks

SAS-TB complements rather than replaces SciSkillBench, DeltaScience or Playground. CASCADE/SciSkillBench tests tool learning and skill accumulation across 116 materials-science and chemistry tasks. DeltaScience contributes scientific acceptance criteria, repeated isolated trials, versioned model+harness comparisons, pass@k versus pass^k and task-difficulty analysis. Playground adds clean-room versus open-wild behavior, human-agent effects, verifier-budget effects and shortcut forensics. Scores across these suites are not directly comparable: task sets, acceptance rules, budgets, environments and statistical units differ.

A 2026 systematic survey of agent evaluation reviewed 259 primary studies and a hand-verified matrix of 17 prominent benchmarks. It argues that contamination, nondeterminism and cost remain under-controlled together, and that the sampled prominent benchmarks did not report complete standardized run-cost records. The sample is not a census of all benchmarks, but it identifies a concrete evaluation gap. SAS-TB should make the following first-class:

- frozen task exposure and split custody;
- exact model and harness identity;
- repeated-run reliability (pass@k and pass^k);
- all-resource cost coverage (wall time, human labor, compute and verifier queries);
- independent skill qualification and explicit scope/toolchain compatibility;
- human delta and open-wild shortcut monitoring;
- sealed holdouts, mutation campaigns and independent score verification.

The goal is not a higher score produced by a larger retry budget. It is a lower-cost, independently verified increase in the set of tasks that can be solved reliably and safely.

## Skill portfolio complementarity — next benchmark track

The next extension should evaluate portfolios of qualified skills, not only individual skills. DeltaScience reports correlated agent outcomes and a gap between its best individual configuration and a hindsight best-of-many oracle. This motivates testing whether a skill portfolio is genuinely complementary rather than merely larger. A separate research protocol is proposed in `SCIENTIFIC_SKILL_PORTFOLIO_COMPLEMENTARITY_V0_1.md`. It measures marginal skill contribution, error correlation, retrieval mistakes, portfolio regret, cost/latency and graceful degradation when a skill is revoked. Oracle union coverage is a diagnostic upper bound only; it is never reported as a deployable agent result.

## Reference implementation validation boundary

The companion local reference implementation currently includes 33 passing tests and a frozen 500-mutation qualification-boundary campaign across 10 threat classes. It has a synthetic 62-row development fixture and accepts cross-scope/cross-toolchain reuse only when the exact target digests occur in the skill's declared qualification compatibility sets. These are scorer-contract checks only. They do not authenticate signatures, identities, permission authority, byte-level evidence, scientific correctness or executed skills.


## Existing Symthaea roadmap integration

The current Symthaea `docs/planning/ROADMAP.md`, Phase 3.2, already lists planned Cerebellum work for action-sequence skill chunking, procedural-memory compression, transfer learning between similar skills, and a skill-reuse benchmark. SAS-TB is intended to supply that work with a rigorous acceptance instrument, not to create a competing skill runtime. The precise implementation module and ownership should be confirmed against the live source tree before any runtime patch; historical architecture documentation and roadmap path names are not proof that a particular implementation file is present or production-ready.

Follow-on implementation tracking is proposed as `SAS-TB-IMPLEMENT-001` after this protocol/schema review.
