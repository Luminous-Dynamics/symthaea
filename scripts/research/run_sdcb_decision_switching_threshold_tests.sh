#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
bin="$(mktemp "${TMPDIR:-/tmp}/sdcb-switch-threshold.XXXXXX")"
trap 'rm -f "$bin"' EXIT
rustc --edition=2021 --test scripts/research/sdcb_decision_switching_threshold.rs -o "$bin"
"$bin"
