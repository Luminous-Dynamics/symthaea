# MON-055 artifact provenance

- Contract: MON-055-v0.1
- Scenario corpus: MON-055-scenarios-v0.1
- Base fixture: synthetic two-account transfer, commit cut 7; all IDs and values are generated test data.
- Implementation language: Go, standard library only; module declares Go 1.23.
- Scope: pure in-memory deterministic reference evaluator and CLI.
- Not included: live infrastructure adapters, cryptographic verification, durable receipt storage, target-side atomic fences, or production mutation authority.
- Validation commands: gofmt -w ., go test ./..., go test -race ./..., go test -count=50 ./..., go vet ./..., go build ./....
- Benchmark commands and pinned runtime details are recorded in BENCHMARKS-v0.1.md; do not mix smoke values with stable results.
