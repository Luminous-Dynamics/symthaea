# Live Symthaea Actuation Stack Audit — 2026-12-16

## Executive result

GitHub is accessible, but the IoT actuation implementation found in this audit is **not on current `main`**. It is distributed across older, open, draft PRs #500, #524, #538 and #549, stacked on each other and substantially diverged from current main.

The correct next move is not to create another executor, action journal, challenge service or outcome verifier. Instead: independently qualify the existing implementation candidates, resolve their ancestry and stale CI, then build the missing terminal-close meta-root.

## Repository baseline

- Repository: `Luminous-Dynamics/symthaea`
- Default branch: `main`
- Observed main HEAD: `aeca088ea69ec4daf3fe372ba275c09cbcc33d89`
- Main push workflows inspected: CI failed and Showroom Integrity failed.
- Main CI run had 30 jobs: 26 failed, 4 succeeded. Failures included workspace/orphan module, MUSE, Clippy, WASM size, formatting, tests and dependency/environment steps. Passing sub-jobs do not make the workflow green.
- On `main`, `crates/domains/symthaea-wisdom/src/lib.rs` exposes only `autopoiesis`, `harmonics`, and `meta_cognition`; the documented Series VI `execution.rs`, `runtime.rs`, and `evidence.rs` are absent. Do not target that old Wisdom API with a new Rust adapter until its owner reconciles the live interface.


- Workspace repair is also incomplete: [PR #14433](https://github.com/Luminous-Dynamics/symthaea/pull/14433) remains an open draft excluding the empty `crates/core/symthaea` placeholder from the workspace glob. [Issue #14438](https://github.com/Luminous-Dynamics/symthaea/issues/14438) records a second `crates/core/symthaea-iit` path with a substantive 5.7 KB parity test but no `Cargo.toml`. Do not treat #14433 alone as restoring workspace metadata, and do not silence #14438 by excluding the substantive test without owner adjudication.

## Existing IoT actuation candidates

| PR | Branch | Observed head SHA | State | Divergence vs main | Latest focused workflow evidence |
|---|---|---|---|---|---|
| [#500](https://github.com/Luminous-Dynamics/symthaea/pull/500) | `agency/iot-actuation-linearization-v0.1` | `b986a75cd7418872312e6d07714f204e3ea12861` | open / draft | 165 ahead, 581 behind | focused candidate run failed/cancelled; no green exact-head claim |
| [#524](https://github.com/Luminous-Dynamics/symthaea/pull/524) | `agency/iot-actuation-durable-attempt-journal-v0.1` | `336daf4f93959d47c03c4849e71fc2c8e182df5c` | open / draft | 177 ahead, 581 behind | attempt-journal and dispatch focused workflows failed at rustfmt surface steps; compiler/tests/Clippy skipped |
| [#538](https://github.com/Luminous-Dynamics/symthaea/pull/538) | `agency/iot-actuation-reconciliation-challenge-v0.1` | `ddfb8c89b198d2c6dfdfc5bdecff9399641737dd` | open / draft | 178 ahead, 581 behind | focused workflow failed at its initial static contract-freeze step; format/toolchain/tests/Clippy skipped |
| [#549](https://github.com/Luminous-Dynamics/symthaea/pull/549) | `agency/iot-actuation-effect-outcome-verifier-v0.1` | `a91130b4ee00717bff244d30c5e3b11b62b23ab6` | open / draft | 179 ahead, 581 behind | focused workflow failed at its initial TCB-freeze step; format/toolchain/tests/Clippy skipped |

The candidates share merge base `2a8b8fd3ab38a9a7fd15dc8ebd98c5e74bbbdfd1`. They are not direct children of current main. PR descriptions retain explicit upstream promotion requirements; reviewer lists and inline threads were empty at inspection. Historical job logs expired (HTTP 410), so the exact static-check error text cannot be recovered here.

## Existing code found

### #500 — actuation linearization

`ActuationLinearizer::with_current_attempt` acquires six current/held roots in a normative order: actuation-trust publication, durable admission reservation, durable semantic head, Xenia transport, device reality and controller/interlock. It takes a common wall-clock read after convergence and uses a fixed 250 ms monotonic handoff horizon. `CurrentActuationAttempt<'a>` is affine, non-cloneable, non-serializable and scoped to an HRTB callback. The crate itself does not perform HAL I/O.

### #524 — durable effect-attempt journal

The device-scoped attempt state includes `Prepared`, `AbandonedBeforePort`, `AdapterAcknowledged` and `AdapterIndeterminate`. Production dispatch requires a rollback-protected journal: local durable write/readback, independent monotonic-anchor CAS, exact confirmation and post-CAS reread precede the privileged port call. Uncertainty poisons the live wrapper; unresolved states block subsequent attempts. Adapter acknowledgement is not physical-realization proof.

### #538 — reconciliation challenge

A fresh OS nonce and canonical wire challenge bind the exact protected journal head, correlation, command, envelope, composition, device, operation, executor, sequence, adapter and source state. It is non-authorizing, says nothing by itself about whether the physical effect occurred, and has a five-second maximum lifetime.

### #549 — physical-effect outcome verifier

Two non-interchangeable proof classes are accepted:
- `ExecutionAndPostcondition`: tamper-evident execution record inside the original actuation window plus fresh postcondition after challenge issuance.
- `NonExecution`: explicit non-execution proof plus tamper-evident log-head commitment and certified coverage of the full original actuation window.

The verifier is device-class/profile scoped and uses fixed Ed25519. Its current-proof fence rechecks current key/trust/policy and validity windows, but **does not serialize concurrent publication of a successor outcome policy/trust generation**.

## Missing boundary and UAR mapping

PR #549 explicitly identifies the next missing component: a held cross-process reconciliation-trust publication meta-root that spans the current outcome fence and exact protected-journal head recheck/mutation.

- **UAR-001:** challenge-bound outcome epistemics and correct use of device-class proof classes.
- **UAR-002:** pre-effect currentness/linearization; stale read and interleaving behavior before physical dispatch.
- **UAR-003:** terminal reconciliation close under held outcome-policy/trust publication, exact challenge/journal/evidence binding, terminal CAS, independent anchor confirmation and lost-ack recovery.

These are evaluation adapters over existing owners, not replacements for the actuation stack.

## Qualification sequence

1. Reconcile stale ancestry of #500/#524/#538/#549 against current main. Do not merge/cherry-pick the whole old stack blindly.
2. Fix the initial exact-head static-freeze/rustfmt failures on updated candidate heads.
3. Run Rust 1.96 formatting and Rust/Cargo 1.94 package-local checks/tests/strict Clippy; preserve Cargo.lock and review intentional changes.
4. Restore full-chain cryptographic, independent-anchor and concurrency/fault-injection tests before promotion.
5. Implement the missing held reconciliation-trust publication root + terminal journal closer.
6. Run UAR-003 with an independent hidden interleaving generator and independently authored verifier over at least two real anchor/storage adapters.

## Claim boundary

This is a GitHub source/metadata/workflow audit, not a local clone build. No Rust source was changed; no Rust toolchain was available in the current container; no physical device was exercised; no old actuation PR was merged or approved. Local Python UAR harnesses do not qualify production Rust or physical actuation.
