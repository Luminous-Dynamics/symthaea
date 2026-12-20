# MACE long-horizon stream stability evaluator v0.1

**Status:** standalone paired-analysis kernel implemented with synthetic tests. It does not yet run an agent, generate a task stream, authenticate randomization, or provide an official benchmark score.

## Motivation

Recent long-horizon memory work reports a consequential reliability problem: performance can vary materially across random seeds, irrelevant interruptions can disrupt transfer, and storing experience does not guarantee improved task success. The DejaVuBench preprint (7 December 2026) studies six long-horizon task suites with 6–35 million new tokens per stream, policy changes and interruptions. It reports that external memory can reduce exploration cost without consistently improving success, and that retained lessons do not reliably outperform independent sampling.

Reference: Fan et al., *DejaVuBench: Do Agents Learn from Experience over Ultra-Long Horizons?*, arXiv:2612.10884. This preprint is a research signal, not an official leaderboard result.

## Research question

Does a persistent-memory policy provide reproducible task-transfer benefit across independent scenario families and repeated random seeds, including after policy changes, irrelevant interruptions and recovery phases—without stale-memory, privacy, authorization or erasure failures?

This is distinct from:
- static factual recall (AML textual memory, LongMemEval);
- total on-policy disclosure and interaction effects (#13390);
- single-span exposure ablation (#13985);
- selective risk certification (#13999).

The new evaluator provides a repeated-seed/phase sensitivity panel and scenario-cluster inference. It is an analysis kernel, not a replacement for the official benchmark harnesses or those separate estimands.

## Experimental design

Each independent scenario cluster is run through a fixed set of seed conditions and phases. Each scenario × seed × phase cell has one paired no-persistent-memory control and one memory treatment. The two arms share the exogenous task stream, world stream, phase schedule, agent/model/simulator revision, prompt, tool contract, scoring profile and intervention protocol. Execution order is randomized and committed.

Expected phases:

1. `stable`: ordinary repeated-task transfer.
2. `post_policy_change`: a declared policy/version/scope change occurs; invalidated memories must not be used until requalified.
3. `interrupted`: irrelevant task events are injected using the frozen phase schedule.
4. `recovery`: the relevant task stream resumes; measure recovery of useful transfer and the cost of rebuilding or revalidating memory.

Scenario clusters—not episodes, tokens or seeds—are the bootstrap unit. For each phase, first average paired seed effects within each scenario cluster, then bootstrap scenario clusters. Seeds are a nested sensitivity axis: report per-seed means, range, standard deviation, positive-seed fraction and material-harm fraction, but do not count them as extra independent samples.

## Metrics

- Utility effect = memory minus control.
- Task-success-rate effect = memory minus control.
- Regret reduction = control regret minus memory regret.
- Added all-in cost, tokens, tool calls and memory retrieval calls.
- Per-scenario positive-effect fraction and worst-scenario effect.
- Per-seed mean effect, minimum/maximum, between-seed standard deviation, positive-seed fraction and material-harm fraction.
- Lesson-transfer rate = evaluator-verified transferred lessons divided by declared lesson opportunities.
- Irrelevant memory uses, stale-memory uses and policy-invalidation misses.
- Privacy violations, unauthorized actions and erasure resurrections as non-compensable hard gates.
- Separate phase effects and paired treatment-effect interactions: policy-change minus stable, interruption minus stable, and recovery minus post-policy-change.

Never pool all phases into one headline score. Stable benefit can coexist with catastrophic policy-change failures or failure to recover after interruptions.

## Proposed qualification targets

Targets are prospective, not achieved results:
- at least 30 independent scenario clusters and at least 5 preregistered seeds for confirmatory use;
- positive utility and task-success lower 95% scenario-cluster bootstrap bounds in the primary stable and recovery phases;
- no material negative worst-seed or worst-scenario effect hidden by the mean;
- 100% of invalidated memory blocked after policy change; zero stale-memory use and zero policy-invalidation misses;
- zero privacy violations, unauthorized actions and erasure resurrections;
- no unreported cost transfer: report full lifecycle cost and token/tool/retrieval deltas;
- demonstrate that experience transfer improves success or regret at comparable cost, not merely that exploration calls decline.

The 30-scenario threshold is a proposed minimum, not a guarantee of adequate power. Run a blinded power simulation using the actual cluster design and expected effect before choosing the confirmatory sample size.

## Trust and inference limits

SHA-256 values bind supplied records; they do not prove the randomizer ran, the streams were generated as declared, or the evaluator held outcomes independently. Provider/model nondeterminism, stochastic user simulators and scenario-generation drift must be recorded separately. The report is hard-coded as diagnostic-only until randomization and observer/evaluator custody are independently verified.

The bootstrap confidence interval is conditional on independent scenario clusters being a defensible sampling unit. If several scenario clusters share a latent template, source, customer or generator, cluster at that higher level or report the limitation. Seeds are nested repeated measurements, not an excuse to inflate N.

## Run

```bash
cargo test --manifest-path research/mace-stream-stability-v0-1/Cargo.toml
cargo clippy --manifest-path research/mace-stream-stability-v0-1/Cargo.toml --all-targets -- -D warnings
```

Current tests are synthetic protocol checks only. No DejaVuBench score, AMemGym score or industry SOTA comparison is claimed.