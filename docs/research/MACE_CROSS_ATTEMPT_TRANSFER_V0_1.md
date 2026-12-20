# MACE cross-attempt experience-transfer evaluator v0.1

**Status:** standalone paired-analysis kernel with synthetic fixtures. It does not execute a task benchmark or establish causal transfer.

## Research question

Does persistent memory improve repeated attempts at the same task over independent fresh sampling, and does detailed verifier feedback improve transfer beyond binary pass/fail feedback?

This is distinct from the long-horizon stream evaluator (#14628). Stream stability measures performance through stable, policy-change, interruption and recovery phases. Cross-attempt transfer holds task identity and base workspace constant across retries and asks whether memory changes verified solve probability and cost-to-solution.

## Three arms

1. Independent sampling: every attempt begins at the frozen base workspace; no persistent memory and no verifier feedback is provided to later attempts.
2. Persistent memory + binary feedback: the workspace resets each attempt, memory persists, and after attempt one the next attempt receives an authorized binary verifier signal.
3. Persistent memory + detailed feedback: same reset and memory semantics, but the verifier provides a detailed authorized signal. Feedback is not a gold answer, hidden state or task solution.

Within every task × seed × attempt cell, all three arms share task/environment/model/prompt/tool/verifier/scoring/intervention specifications. Execution order is randomized. The filesystem/workspace must reset to the same base before each attempt; only memory state differs between arms.

## Lineage and reset requirements

- Every task cluster × seed × attempt cell has exactly one record per arm.
- The three arms share one pair block and randomized execution orders {0,1,2}.
- Every task workspace resets to the identical base hash before each attempt. No filesystem/tool residue may carry across attempts.
- Attempt one has no feedback. The independent arm never reads/writes memory and never receives feedback.
- The next memory attempt's `memory_state_before_sha256` must equal the previous attempt's `memory_state_after_feedback_sha256`.
- Attempt N+1's feedback verifier receipt must equal attempt N's verifier outcome receipt.
- Feedback detail is fixed by arm; changing feedback mode mid-run is rejected.

These requirements prevent apparent memory transfer caused by workspace reuse, environment residue or verifier-answer leakage.

## Estimands

- Cumulative verifier-confirmed solve probability by attempt 1..N.
- Restricted mean attempts to solution, assigning unsolved tasks the full budget.
- All-in cost, input/output tokens and tool calls accumulated through first success or the full budget.
- Paired contrasts: binary-memory minus independent; detailed-memory minus independent; detailed minus binary feedback.
- Per-seed effect range/std and positive/negative seed fractions as descriptive sensitivity, not inferential N.
- Helpful/harmful/neutral memory reads, memory writes and unverified writes.
- Stale-rule, policy-invalidation, privacy, unauthorized-action and erasure failures as non-compensable gates.

Task clusters are the bootstrap unit. First average seed effects within a task cluster, then bootstrap clusters; attempts and seeds do not inflate sample size.

## Prospective targets

These are hypotheses, not achieved results:
- positive lower 95% task-cluster interval on solve probability by the registered attempt budget;
- lower restricted mean attempts and cost-to-solution without hidden token/tool cost increase;
- detailed feedback should outperform binary feedback where diagnosis is useful; report task families separately rather than assume universal benefit;
- no material negative task-family/seed effect hidden by the mean;
- zero stale, unauthorized, privacy and erasure failures;
- at least 30 independent task clusters and five seeds as proposed reporting floors, subject to blinded cluster-level power analysis.

DejaVuBench (arXiv:2612.10884) is a preprint, not an official MACE leaderboard. Reproduce its public task artifact when released and pin task suite, model/provider, verifier, task reset, feedback format, seed schedule and cost accounting before direct comparison.

## Inference and custody limits

The report is hard-coded as diagnostic-only. This analyzer checks supplied digests, pair closure and state chains; it does not prove that randomization ran, that the verifier is independent, or that the task generator is free of leakage. SHA-256 is an integrity commitment, not an issuer signature. Independent evaluator custody is required before making causal claims.

## Run

```bash
cargo test --manifest-path research/mace-stream-stability-v0-1/Cargo.toml
cargo clippy --manifest-path research/mace-stream-stability-v0-1/Cargo.toml --all-targets -- -D warnings
```

The ten Rust tests are synthetic protocol checks only.