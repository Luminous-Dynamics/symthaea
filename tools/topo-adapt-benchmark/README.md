# topo-adapt-benchmark

A deterministic evaluator for the synthetic fixtures owned by TOPO-ADAPT-001
(issue #14123).

## Run

From the repository root:

    cargo test -p topo-adapt-benchmark
    cargo run -p topo-adapt-benchmark

The crate uses the workspace's existing serde, serde_json and blake3 dependencies.
The JSON fixture is embedded at build time from the fixtures directory.

The CLI prints every no-edit/candidate evaluation and a separate
`one_step_candidate_sweep_oracle_upper_bound` decision. The oracle maximizes
served flow, then minimizes declared edit plus one-step maintenance cost; it
has complete candidate visibility and is not a distributed or learned policy.

The CLI also prints the fixture BLAKE3 digest and an optional GITHUB_SHA. When
the source SHA is unavailable it emits null; such a run is not a source-bound
qualification receipt.

## Contract

- Directed integer capacities.
- Exactly one source per episode.
- Forward-time, sink-specific demand schedules.
- Candidate edges remain inactive until selected.
- Graph-edit budget enforced before evaluation.
- Node, edge and intervention references validated.
- Maximum flow calculated with an augmenting-path residual network.
- Minimum cut independently obtained by exhaustive partition enumeration.
- Flow/cut disagreement is a hard error.
- The exhaustive cut oracle is capped at 20 graph nodes in v0.1.

The evaluator reports flow, min-cut, accepted edit count, declared edit cost and
one-step edge-maintenance cost separately. Message bytes and controller updates
are declared fixture budgets but are not charged to a policy until a controller
actually emits message/update traces.

This is a benchmark evaluator, not a learned controller. It does not model
biological transport, bioelectricity, physical repair or industrial actuation.

## Stateful trajectory replay (P0 research API)

The `EpisodeRuntimeState` API is the sequential counterpart to the static
`evaluate_episode` evaluator. It maintains accepted candidate edges, demand
changes, event/action IDs and cumulative edit/maintenance ledgers across ticks.

A caller supplies each tick's event batch and at most one bounded
`PolicyAction`. The runtime:
- applies events to a persistent graph;
- rejects same-tick conflicting mutations to one resource;
- requires strictly increasing ticks and does not allow callers to skip a
  fixture demand/intervention time;
- requires each action to bind to the exact previewed pre-action state digest;
- applies cumulative edit and maximum-active-edge limits;
- treats repeated action/event IDs idempotently;
- computes max-flow and an exhaustive independent min-cut before and after the
  action;
- emits deterministic state and event digests and a per-tick receipt.

The P0 action surface is intentionally small: no-op, add a candidate edge,
defer and abstain. Remove/rewire, capacity changes, richer observation
requests, multi-agent authority and a learned controller are not implemented
in this slice.

Message bytes and controller updates are `None` (unmeasured), not zero. The
runtime must not claim to enforce those budgets until a controller adapter
produces actual message and update traces. Maintenance cost is charged once per
active edge per simulated tick in the current research accounting unit; this
is a synthetic accounting convention, not measured physical energy or money.

Thirteen tests are authored for repeated disruption, the snapshot-reset negative control, persistent runtime-created edges,
cumulative budgets, event-order invariance, conflict rejection, duplicate
action IDs and event IDs, stale pre-state digests, deterministic replay,
demand persistence, skipped-schedule rejection and context-bound state digests.

Run:
    cargo test -p topo-adapt-benchmark


## Exact robust viability and recoverability oracle (P0 reference lane)

The viability module adds two separate exact finite-state calculations:

- solve_robust_viability() computes a finite-horizon kernel with controller-first / disturbance-second quantifier order. All hidden states sharing an observation must accept one common action. It accounts for per-step holding cost, action cost, outcome-specific debit and a protected terminal reserve.
- solve_recoverability(deadline) computes whether a target capability envelope can be reached in at most the deadline, and reports minimum steps, minimum starting budget and a first-action witness. Unreachable remains None, not a fabricated finite recovery time.

The exact oracle is bounded to 64 states, 64 actions, 32 steps, 128 resource units and 16,384 outcome rows. These are small-instance reference limits, not scalability claims. The model is a conservative memoryless observation policy; longer-history belief-state control, stochastic viability, learned policies, physical models and cryptographic authority are outside this slice.

Run:

    cargo test -p topo-adapt-benchmark

Fifteen viability/recoverability tests are authored. The source has not been compiled or executed on this final PR head; CI and formatting results must be checked on that exact head before promotion. The module is a synthetic reference oracle, not a learned policy or industrial/physical qualification.

See docs/research/TOPO_ADAPT_VIABILITY_ORACLE_V0_1.md for the formal contract, benchmark tournament, research hypotheses, falsifiers and promotion gates.


## Exact two-agent one-decision operational viability reference

The `decentralized` module adds a deliberately bounded two-agent reference for the
centralized-versus-operational distinction in issue #14349.

- The centralized reference respects a declared global observation partition.
- Each decentralized agent chooses an outgoing message using only its own local
  observation.
- A recipient sees only the declared payload, and only when delivery meets the
  decision deadline.
- Each local action depends only on that agent's local observation and the
  payload actually delivered by the other agent.
- The joint action must be admitted in every possible initial hidden world.
- Every declared adversarial outcome must reach an admissible terminal state
  while preserving the complete action/message/maintenance/disturbance budget
  and protected terminal reserve.
- The exact local policy tables are exhaustively enumerated under explicit
  caps. Cap exhaustion is an error, not a partial viability result.

This first slice supports one joint decision followed by terminal outcomes.
It does not yet implement multi-step decentralized policy trees, request/answer
protocols, packet loss/duplication/queueing, agent churn, probability models,
or a production message runtime. Message costs in this reference are explicit
model inputs; the existing sequential replay still treats message-byte traces
as unmeasured until a real adapter supplies them.

Eleven unit tests are authored for information asymmetry, timely and late
messages, terminal reserve protection, zero-communication policies, centralized
observation aliasing, adversarial unsafe outcomes, invalid successors,
cumulative action/maintenance/disturbance debits, input-order invariance and independently written exhaustive centralized and decentralized policy-table
cross-checks over a tiny parameter sweep.

Run:

    cargo test -p topo-adapt-benchmark

No compile/test result is implied by the presence of authored tests. The exact
PR head must pass the repository's actual Rust formatting, compilation, tests
and independent review before promotion.


## Two-stage decentralized multi-step protocol verifier (v0.1)

The `multistep` module consumes the finite two-stage local-history fixture:

- each agent's action is selected from its own local history;
- a message is visible only after declared timely delivery;
- all listed hidden worlds and delivery traces are checked;
- message debit is charged on send, including late or dropped messages;
- cumulative action/resource debit and protected terminal reserve are checked;
- hidden-world-indexed policy fields are rejected;
- the positive frozen-policy result includes explicit resource totals.

The crate embeds the fixture at build time and checks its seven frozen-policy known answers:

    cargo test -p topo-adapt-benchmark multistep::

This module is a **fixed-policy verifier**, not the Python reference's policy synthesizer. The synthesis-specific fixture expectation fields are intentionally ignored here. The Rust slice is limited to two agents, two decision stages, one directed message opportunity at stage one and finite delivery traces. It does not yet implement arbitrary horizons, multi-round request/reply, acknowledgement knowledge, arbitrary channel queues, or general decentralized synthesis.

The new module was authored on top of PR #14391's one-decision oracle branch. Ten authored unit tests cover the frozen-policy labels, service-versus-policy-exhaustion distinction, hidden-world leakage, resource reserve, adverse outcome, timestamp, expiry and stage-successor mutations. Exact Rust compilation, formatting and tests remain unverified in this execution environment because `cargo` and `rustc` are unavailable. A skipped PR workflow is not a pass.
