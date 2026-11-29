# NixWard custom command authority boundary v0.1

## Implemented in this slice

- Legacy \`NixOSCommand::Custom.safety_level\` remains in the serialized enum for compatibility, but is no longer trusted by authorization logic.
- Every arbitrary custom executable/argument vector is classified as \`SafetyLevel::Destructive\`.
- \`custom_auto\` no longer uses string-substring heuristics to determine authority.
- \`execute_confirmed\` is crate-private. External consumers must use the public gated \`execute\` interface.
- Regression tests construct a malicious shell command explicitly labelled \`ReadOnly\` and verify that it receives the destructive tier and cannot bypass the Φ gate.

## Limits

This is a fail-closed reduction in authority, not a complete capability authorization model.

- The daemon's existing watchdog approval is still an application-level approval mechanism; it is not a signed capability or durable policy receipt.
- In-crate callers of \`execute_confirmed\` remain privileged and must be reviewed as trusted control paths.
- No exact target identity, executable inode/hash, environment digest, working-directory digest, diff digest, approval expiry or single-use nonce is yet bound into a capability.
- Typed service-manager, generation-management and rollback commands should gradually replace arbitrary subprocesses, reducing the Custom surface.
- Φ remains a risk/attention signal, not a substitute for policy or authorization.

## Next gates

1. Replace caller-visible arbitrary subprocess construction with an opaque approved capability.
2. Bind approval to target identity, executable and argument digests, environment, working directory, proposed diff, effect class, expiry and single-use nonce.
3. Require the daemon's watchdog to return a receipt bound to the exact plan and current target evidence, not merely an "approved" string.
4. Add mutation tests for symlink/path replacement, environment drift, argument drift, target drift, stale approval and replay.
5. Migrate known actions to typed operations and keep arbitrary commands deny-by-default.
