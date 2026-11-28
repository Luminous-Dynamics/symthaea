# MON-057 — Composite recovery proof-bundle compiler v0.1

MON-054/055/056/041/050/053 each establish different proof obligations. MON-057 composes their already-evaluated outputs into one exact claim without replacing their evidence owners or granting target mutation authority.

## Contract

A claim binds claim ID, target ID, scope digest and recovery-cut digest. Required roles are explicit. Optional roles are explicit and cannot substitute for required roles. Every sub-proof must bind the same claim/target/scope/cut. Duplicate roles and mismatched bindings block; an unrecognized proof role is indeterminate and cannot satisfy a mandatory role.

Disposition precedence:
- any definite mismatch, required blocked proof or expired required proof => blocked;
- otherwise missing, unknown, indeterminate or unexpiring required proof => indeterminate;
- only complete qualified mandatory proof closure => qualified.

The current validity lease is the minimum expiry among all required proofs. The lease is emitted only when every mandatory proof is present, qualified, identified and has a future known expiry, and no other bundle-level blocker or uncertainty remains. Expiry is checked against an explicit evaluation time, not ambient wall clock. No required roles is indeterminate. The result always sets production_use_permitted=false.

## Boundaries

The compiler treats sub-proof digests as opaque identifiers; it does not verify signatures, signer authority, historical revocation or source authenticity. The respective MON evidence owners must establish those facts. It also does not perform target authorization or issue permits. MON-053's one-use admission path remains separate and final.

The digest is a deterministic, versioned Go JSON encoding over sorted role/proof slices. It is not RFC 8785 JCS, a signature or a trust root.

## Run

From oracle/: go test ./..., go test -race ./..., go test -count=50 ./..., go vet ./..., go build ./....
CLI: go run ./cmd/mon057-bundle < ../fixtures/BASE-BUNDLE-v0.1.json
Exit 0 for qualified, 2 for blocked/indeterminate, 1 for malformed input.

This is an in-memory reference compiler. No live connectors, cryptographic verification, durable receipts, or production authorization are included.
