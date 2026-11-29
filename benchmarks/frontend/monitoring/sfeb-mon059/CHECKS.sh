#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for cmd in go jq sha256sum; do
  command -v "$cmd" >/dev/null 2>&1 || { echo "required command missing: $cmd" >&2; exit 69; }
done
cd "$ROOT"
if [ -n "$(gofmt -l ./oracle ./cmd)" ]; then
  gofmt -l ./oracle ./cmd >&2
  exit 1
fi
go vet ./...
go test ./...
go test -race ./...
go test ./oracle -count=50
go build ./...
jq -e '.profile == "mon059-consumer-group-effect-offset-v0.1" and (.scenarios|length)>=25 and ([.scenarios[].id]|unique|length)==(.scenarios|length) and all(.scenarios[];.expected_disposition=="qualified" or .expected_disposition=="blocked" or .expected_disposition=="indeterminate")' oracle/testdata/FAULT-MATRIX-v0.1.json >/dev/null
for fixture in oracle/testdata/*.json; do jq -e . "$fixture" >/dev/null; done
for schema in oracle/testdata/*.schema.json; do jq -e . "$schema" >/dev/null; done
if command -v check-jsonschema >/dev/null 2>&1; then
  check-jsonschema --schemafile oracle/testdata/INPUT-v0.1.schema.json oracle/testdata/POSITIVE-v0.1.json
  check-jsonschema --schemafile oracle/testdata/FAULT-MATRIX-v0.1.schema.json oracle/testdata/FAULT-MATRIX-v0.1.json
else
  echo "check-jsonschema unavailable; strict-decoder/fixture tests and jq syntax checks remain active."
fi
if [ "${MON059_RUN_SCALE_BENCHMARK:-1}" = "1" ]; then
  go test ./oracle -run '^$' -bench 'BenchmarkEvaluate(1K|10K|100K|1M)$' -benchtime=1x -benchmem
fi
echo "MON-059 offline checks passed. Live Kafka/PostgreSQL and authenticated evidence checks are not part of this script."
