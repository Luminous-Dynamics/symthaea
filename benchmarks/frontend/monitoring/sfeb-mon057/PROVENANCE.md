# MON-057 provenance

- Contract: MON-057-v0.1.
- Fixtures: synthetic proof bundle with six mandatory proof roles and one optional role.
- Runtime: Go standard library only, module declares Go 1.23.
- Scope: deterministic in-memory proof-role composition.
- Not included: signature verification, signer authority, source authenticity, historical revocation evaluation, durable evidence ledger, target-side fencing or production authorization.
- Required checks: gofmt, tests, race tests, 50 repeated tests, vet, build, Draft 2020-12 fixture validation.
