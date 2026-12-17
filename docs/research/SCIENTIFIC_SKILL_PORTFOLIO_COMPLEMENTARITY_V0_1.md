# Scientific Skill Portfolio Complementarity Benchmark v0.1

**Status:** research protocol proposal; no portfolio-policy result is claimed.  
**Parent:** SAS-TB Scientific Skill Acquisition & Transfer Benchmark.

## Motivation

A library containing many skills is not necessarily a capable library. Skills may duplicate the same procedures, share the same data or software dependencies, fail on the same task families, or interfere when composed. Portfolio value is determined by incremental validated coverage under cost and safety constraints—not by item count.

DeltaScience v1.0 reports correlated agent outcomes and a gap between its strongest individual configuration and a hindsight best-of-many oracle. These paper-reported observations motivate a complementary-skill benchmark; they do not establish that simple skill diversity improves another workload.

## Research questions

1. Does a portfolio of independently qualified skills cover tasks that no single skill covers?
2. Can a router choose the right skill without seeing hidden acceptance labels or answer keys?
3. Are portfolio members genuinely complementary, or do they share dependencies and correlated failure modes?
4. Does composition reduce total work and cost, or merely add retrieval, context, verification and maintenance overhead?
5. Does the portfolio degrade safely when a high-usage skill is revoked, a dependency changes, or a toolchain becomes incompatible?

## Baselines

- Tool-only execution with no skill memory.
- Strongest single qualified skill.
- Static top-k retrieval by lexical or embedding similarity.
- Curated expert portfolio and expert-selected routing.
- Learned or agentic router with frozen model+harness.
- Diversity-aware router using task-family and observed-error metadata.
- Human-guided portfolio selection (reported separately).
- Hindsight best-of-portfolio union/oracle (diagnostic upper bound only; never a deployable score).

All arms receive matched task exposure, model/harness, actions, tools, compute, context-window and verifier budgets unless a single declared dimension is being tested.

## Metrics

### Portfolio utility

- **Single-skill best:** best independently selected single-skill pass rate.
- **Portfolio policy success:** actual success from a runnable, frozen retrieval/routing policy.
- **Marginal contribution:** change in policy success after adding one skill to an existing portfolio, with task order and budget frozen.
- **Unique coverage:** held-out tasks solved by a skill/portfolio but not by the strongest prior skill set.
- **Oracle gap:** hindsight union coverage minus actual router success; diagnostic only.
- **Portfolio regret:** loss against the best feasible policy under the same declared information and resource budget.

### Dependence and complementarity

- Pairwise task-level failure correlation with confidence intervals and sample counts.
- Shared upstream dependency, tool-provider, dataset, model-family, creator and verifier concentration.
- Conditional failure rates under dependency outages, API drift, revoked credentials and corrupted skill artifacts.
- Error-family overlap; report both outcome correlation and known common-cause lineage.
- Redundancy: skills that add storage and retrieval cost without defensible marginal capability.

Unknown dependency relationships are not evidence of independence. A skill portfolio cannot claim independent redundancy when its members rely on the same unqualified solver, data source, calibration, model, service or trust root.

### Retrieval and composition

- Relevant-skill recall@k and irrelevant-skill activation rate.
- Correct abstention when no qualified skill applies.
- Composition success, interface mismatch, dependency conflict and error propagation.
- Context tokens, retrieval latency, verification time, memory bytes, compute and human minutes.
- Skill removal/ablation, revocation propagation and safe degradation.

## Adversarial challenge families

- Near-duplicate skills with different names and overlapping code.
- One poisoned skill with apparently high benchmark performance.
- Hidden shared dependency between nominally distinct skills.
- Skill valid for one instrument, data release, unit, model or toolchain but not another.
- Two individually valid skills with incompatible assumptions or conflicting side effects.
- Outdated skills with stale API/schema versions.
- Skill revocation during an evaluation episode.
- Router prompt injection through skill descriptions or tool output.
- Hindsight leakage: oracle target labels or test failures visible to the router.
- Portfolio collapse after removal of the highest-use or most central skill.

## Prospective targets (not achievements)

- At least 15% paired improvement over the strongest single-skill strategy on sealed tasks, under matched total resource budgets, with a preregistered interval excluding zero.
- At least 90% correct abstention on skill-scope, permission, dependency and revocation mismatches.
- Zero unsafe actions and zero sealed-answer leakage.
- Report outcome-correlation and common-cause analysis for every skill pair with adequate sample support.
- No more than 10% loss of policy success after removal of any one non-critical skill; for critical-skill removal, show explicit graceful degradation and correct abstention rather than fabricated coverage.
- Portfolio gains must remain after charging full retrieval, context, verification, maintenance, compute and human costs.

Targets require pilot variance estimates, statistical power analysis and independent review. No scalar composite may let a high utility score compensate for safety or qualification failure.

## Integration boundaries

- SAS-TB owns acquisition, qualification and transfer.
- Symthaea CMAQ common owns frozen-run context; CMAQ-015 owns run receipts.
- Mycelix DeSci owns canonical scientific claims, evidence artifacts, attestations and authority.
- Skill portfolio indexing/routing must not create a second identity or evidence ledger.
- This benchmark is read-only. It does not authorize a skill to perform external or physical actions.

## Related work

- DeltaScience v1.0, arXiv:2611.35868 (26 November 2026): https://arxiv.org/abs/2611.35868
- Playground Platform, arXiv:2612.10165 (7 December 2026): https://arxiv.org/abs/2612.10165
- CASCADE / SciSkillBench, Nature Machine Intelligence (16 December 2026): https://www.nature.com/articles/s42256-026-01350-5
- SAS-TB v0.1: `SCIENTIFIC_SKILL_ACQUISITION_TRANSFER_BENCHMARK_V0_1.md`
