#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT
SOURCE="scripts/research/sdcb_gaussian_threshold_enclosure.rs"
rustc --edition=2024 --test "$ROOT/$SOURCE" -o "$TMP_DIR/sdcb-gaussian-tests"
"$TMP_DIR/sdcb-gaussian-tests"
rustc --edition=2024 "$ROOT/$SOURCE" -o "$TMP_DIR/sdcb-gaussian"
"$TMP_DIR/sdcb-gaussian"
