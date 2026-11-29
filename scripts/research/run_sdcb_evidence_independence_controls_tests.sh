#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
bin="$(mktemp "${TMPDIR:-/tmp}/sdcb-evidence-independence.XXXXXX")"
trap 'rm -f "$bin"' EXIT
rustc --edition=2021 --test scripts/research/sdcb_evidence_independence_controls.rs -o "$bin"
"$bin"
