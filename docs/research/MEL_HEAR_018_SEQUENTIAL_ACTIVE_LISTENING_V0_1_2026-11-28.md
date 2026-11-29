# MEL-HEAR-018 — Sequential active listening under hard budgets v0.1

**Status:** deterministic finite-state planner contract and XOR / redundant-probe reference implementation. This is not a calibrated auditory likelihood model or a real-audio performance result.

## Paradigm

MEL-HEAR-014 (#14283) implements a one-step myopic EVSI selection policy. That is a useful interpretable baseline, but it can stop too early when measurements are complementary.

MEL-HEAR-018 asks which *sequence* of measurements minimizes expected task decision loss plus a declared cost penalty, under a hard resource budget and a finite lookahead horizon. It is a bounded partially observable decision problem over supplied likelihoods—not a claim of globally optimal active sensing.

## Decision objective

For hidden hypotheses H, belief b, decisions D, loss L and stop decision d:

`R(b)=min_d Σ_h b(h)L(d,h)`

For finite-horizon lookahead over available actions a and action outcomes y:

`V_k(b,r,U) = min { R(b), min_a [ λ c(a) + Σ_y p(y|b,a) V_{k-1}(τ(b,a,y), r-c(a), U∪{a}) ] }`

where:
- r is the remaining hard scalar resource budget;
- U is the set of actions already used (no repeated use in v0.1);
- c(a) is measured/declared action cost;
- p(y|b,a) is computed from supplied likelihoods;
- τ is the Bayesian posterior for the hypothetical branch;
- λ converts cost to the same objective units as decision loss.

The implementation reports expected final decision risk, expected total cost, objective and worst-case path cost. It stops whenever no measurement sequence beats the terminal decision or cannot fit the remaining budget.

**Important:** this planner's expected branches are hypothetical. They are not actual observations. It does not update a live belief with a fabricated result. A runtime adapter must accept an actual observation, validate its source/action/result receipt, and then replan from that observed outcome.

## Exact complementarity counterexample

Four equiprobable hidden states encode two bits. The decision target is their XOR.

- Action A observes bit 1 exactly.
- Action B observes bit 2 exactly.
- Either action alone leaves XOR uniformly uncertain; one-step EVSI is zero.
- A→B determines XOR exactly; expected decision risk falls from 0.5 to 0.

With each action costing 1 and λ=0.1, the two-action sequence objective is 0.2, better than stopping at 0.5. A one-step policy must stop; a two-step planner must choose the two-action sequence.

This is a synthetic known-answer counterexample to greedy measurement selection, not an audio experiment.

## Redundant-probe control

A first action reveals the target decision directly. A second action repeats the same observation. The optimal plan performs the first action and stops; executing the second adds cost without improving decision risk.

## Benchmark policies

Compare under identical priors, loss matrices, likelihood models and actual resource accounting:

1. Always-run-all.
2. Fixed/heuristic measurement sequence.
3. Random admissible action.
4. Entropy reduction per cost.
5. Myopic one-step EVSI (#14283).
6. Finite-horizon dynamic programming (this slice).
7. Exhaustive oracle on small state/action spaces.

Do not treat the planner's input likelihood table as calibrated merely because it is digest-bound. Validate likelihoods on held-out renderers, sources, rooms, interventions and performers. Report predicted-vs-achieved risk reduction and likelihood drift.

## v0.1 bounded contract

- At most 6 hypotheses, 6 actions, 4 decisions, 4 outcomes per action and 4 lookahead steps.
- Each action is single-use.
- Priors and per-hypothesis outcome likelihoods must normalize.
- Losses, probabilities, costs, λ and budgets must be finite and valid.
- Action cost is strictly positive; all realized action paths remain within the hard budget.
- Deterministic tie-breaking uses lexicographic action/decision IDs, not caller input order.
- Zero-probability outcomes are omitted from the conditional plan and never treated as observations.
- The evaluator accepts immutable action-likelihood and cost-profile digests.
- Reference labels and future outcomes are not part of the planner-facing problem.

The initial scalar cost budget is intentionally narrow. Multiple hard resource dimensions (wall time, energy, peak memory and human review) are a follow-on version, not silently approximated as the same unit.

## Deliverables

1. Versioned JSON Schema and known-answer fixtures.
2. Standalone Rust evaluator for finite-horizon planning with exact bounded recursion.
3. One-step comparator and terminal Bayes decision.
4. Plan tree with conditional outcome branches, no actual observation claims.
5. XOR complementarity, redundant action, cost trap, budget, normalization and input-order mutation tests.
6. Rust 1.96 exact-head format/test/strict-Clippy workflow.

## Prospective qualification targets (not results)

- 100% correct optimal value and policy class on deterministic finite-state fixtures.
- Zero hard-budget violations on any branch.
- Zero repeated-action use in v0.1.
- Zero fabricated zero-probability outcomes.
- Zero result dependence on action/outcome/hypothesis input order.
- Zero future-outcome or reference-label leakage to a selected action.
- At least 15% lower achieved Bayes risk at equal budget than one-step EVSI and entropy/cost on a preregistered complementary-probe audio cohort.
- At least 20% lower total cost at matched risk on a preregistered redundant-probe cohort.

These are research targets and require real measurements before any performance claim.

## Integration

- #14283 / MEL-HEAR-014 remains the myopic baseline.
- #14227 / MEL-HEAR-011 owns acoustic analysis views and evidence support.
- #14282 / MEL-HEAR-012 owns byte-bound interventions and receipts.
- #14335 / MEL-HEAR-017 supplies source/event hypotheses and identifiability.
- #14365 / MEL-HEAR-019 supplies qualified reference envelopes for real human-labeled evaluation.
- #10417 owns the external comparison ledger.

## Claim boundary

The planner optimizes the supplied finite hypothesis set, likelihoods, loss, costs and lookahead. It does not prove the hypothesis set is complete, calibrate the likelihood model, establish causal identifiability, or guarantee global optimality beyond its finite horizon/action catalogue.

## Receipt-bound execution extension — 29 November 2026

The finite-horizon planner is now paired with an executable state-transition contract in `research/melothaea-sequential-active-listening-v0-1/src/runtime.rs`.

### Execution lifecycle

`Ready → Planned → ReceiptValidated → PosteriorUpdated → Replanned → (Planned | Stopped)`

Every observation receipt is checked against:
- session ID, step/plan epoch and task ID;
- exact original source-audio digest and sample clock;
- the action selected by the freshly recomputed current plan;
- action implementation and complete configuration digests;
- likelihood-model and cost-profile digests;
- exact half-open sample support, sample rate and channel count;
- declared outcome vocabulary, materialized result digest and upstream evidence-receipt digest;
- measured positive cost, which is deducted from the remaining budget.

An observation is consumed once. Repeated action IDs and receipt IDs, stale step numbers, wrong-source receipts, wrong supports, changed action configurations and unknown outcomes are rejected before belief mutation.

### Fail-closed realized outcomes

- A valid outcome performs one Bayesian update and triggers replanning from the posterior and measured cost.
- An outcome with zero probability under the current belief/model is retained in history and ends the session as `likelihood_contradiction`; the posterior is not silently renormalized.
- A cost that exceeds the remaining hard budget is recorded as an actual overrun and terminates further measurement. Forecast cost is not substituted for measured cost.
- If the budget or horizon is exhausted, or the replanned policy chooses Stop, the session terminates with the Bayes decision under the supplied posterior/loss matrix. That decision is not asserted to be ground truth.

The synthetic XOR runtime fixture replays two actual receipts: probe A identifies the first bit; the runtime then recalculates and selects probe B; the second observation resolves XOR. The fixture is a deterministic state-machine check, not an audio experiment.

### Operational boundary

The runtime verifies receipt fields and their digest bindings. The host remains responsible for recomputing the audio/result hashes and obtaining the upstream source/support receipt from the audio evidence substrate. Durable production storage must be monotonic or append-only to prevent rollback to an earlier session snapshot. The module is not a signature authority, secure storage implementation, PCM decoder, or calibrator.

Qualification still requires exact-head Rust formatting, tests and strict Clippy. All real-audio EVSI claims remain gated on MEL-HEAR-020 likelihood calibration and actual-outcome evaluation.
