# NixWard signed approval receipts v0.1

## Implemented primitive

This module is a cryptographic and replay-resistance primitive, not yet the end-to-end watchdog migration.

- Ed25519-signed claims with a domain-separated signing payload.
- Exact binding to structured command digest, target identity digest, observed pre-state digest, proposed diff digest and effect class.
- Bounded issue/verification windows, with a five-minute default verifier TTL and 30-second future-clock skew.
- Cryptographically random 128-bit nonce.
- Durable, atomic single-use nonce consumption using create-new files in a private (0700) ledger directory.
- Receipt digest for audit linkage.
- Opaque non-cloneable VerifiedApproval token returned only after successful signature/context verification and nonce consumption.
- Tests for valid verification, replay, concurrent replay attempts, command/target/pre-state/diff/effect drift, tampering, expiry, future issuance, excessive TTL and insecure ledger permissions.

## Security boundary

The daemon/TUI have **not** been migrated in this PR. The existing watchdog_verdict.txt text approval path remains active until integration replaces it. The public execute_confirmed method also remains a privileged bypass. Do not treat this primitive as an end-to-end enforced approval system yet.

Next integration:
1. Provision the TUI signing key and daemon public key separately, with strict ownership and file modes.
2. Have the daemon publish a fresh request containing exact command, target, state and diff digests.
3. Have the TUI display the complete request and sign only after explicit operator input.
4. Have the daemon verify against a freshly recomputed binding, consume the nonce, then call an API requiring VerifiedApproval.
5. Remove acceptance of Approved, A and yes text values.
6. Serialize verification and execution through one action state to avoid a verify-to-execute race.
7. Add integration tests for key rotation/revocation, restart/replay, symlink replacement, target drift, stale pre-state, diff drift and approval theft.

## Non-claims

- Nonce replay is blocked, but privileged replacement of the ledger directory is not solved by this primitive alone.
- A valid receipt proves exact operator authorization; it does not prove the action is safe.
- Context digests must come from current trusted target observations and canonical structured data.
- No end-to-end daemon/TUI authorization test is claimed.
