#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
bin="$(mktemp "${TMPDIR:-/tmp}/sdcb-large-n-frontier.XXXXXX")"
trap 'rm -f "$bin"' EXIT
rustc --edition=2021 --test scripts/research/sdcb_large_n_bernoulli_frontier.rs -o "$bin"
"$bin"
