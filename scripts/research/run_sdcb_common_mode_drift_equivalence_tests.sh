#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT
SOURCE="scripts/research/sdcb_common_mode_drift_equivalence.rs"
rustc --edition=2024 --test "$ROOT/$SOURCE" -o "$TMP_DIR/sdcb-drift-equivalence-tests"
"$TMP_DIR/sdcb-drift-equivalence-tests"
rustc --edition=2024 "$ROOT/$SOURCE" -o "$TMP_DIR/sdcb-drift-equivalence"
"$TMP_DIR/sdcb-drift-equivalence"
