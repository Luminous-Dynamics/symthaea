# NixWard process supervision v0.1

## Implemented contract

Every command routed through NixOSExecutor::execute, execute_confirmed, the bounded rollback path, and the generation probe now uses a shared direct-child supervisor.

- Runtime is bounded by ProcessLimits::timeout (default: 30 minutes).
- The direct child receives a kill request on timeout and is waited on for a bounded grace period.
- stdout and stderr are drained concurrently and retained independently up to output_limit_bytes each (default: 1 MiB per stream). Bytes beyond the cap are discarded while draining continues.
- Spawn failure is distinct from timeout.
- A mutating command that exits non-zero is also classified as `OutcomeUnknown`: process exit does not prove that partial effects did not occur. Read-only non-zero exits remain ordinary failures.
- Cancellation aborts the stdout/stderr reader tasks as well as relying on Tokio's direct-child `kill_on_drop` safeguard.
- Timeout is represented as ExecutionResult::TimedOut; inability to establish child/pipe finality is OutcomeUnknown.
- Timed-out and unknown outcomes are recorded in executor history and excluded from successful execution counts.
- A plan seeing either outcome stops immediately, marks the step ReconciliationRequired, skips later steps, and does not launch blind compensating rollbacks.

## Explicit non-claims

This is not a durable transaction journal and does not make system mutations atomic.

- A command can change the host before its deadline or return non-zero after partial work; killing it does not reverse those effects.
- The supervisor currently manages the direct child, not a complete process group or cgroup. Descendants may outlive their parent.
- A dropped caller does not have a durable external supervisor or persisted transaction receipt. kill_on_drop is a best-effort direct-child safeguard.
- Output capture is bounded, but the output artifact is not yet content-addressed or persisted independently.
- A successful process exit is not proof of the requested postcondition. Independent observation and state reconciliation remain required.
- Nix evaluation/build sandboxing, target identity authentication, approval binding, and mutable-data recovery remain separate assurance layers.

## Next qualification gates

1. Add a persistent execution ID and append-only event journal before process spawn.
2. Run child processes in a dedicated process group/cgroup and prove descendant cleanup.
3. Reconcile target generation, service state, package state, configuration digest and relevant mutable data after every timeout.
4. Add VM fault injection at spawn, mid-build, activation, post-activation, caller cancellation and host reboot boundaries.
5. Require independent postconditions before marking a plan step complete.
6. Treat a known process exit with a non-zero result on a mutating command as an uncertain host state; do not launch compensations until reconciliation establishes the state.
