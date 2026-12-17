#!/usr/bin/env bash
# Execute the preserved attack demonstrations for the explicitly quarantined
# Symthaea HDC crypto research code. This does NOT test or certify any
# production cryptographic construction.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if ! command -v cargo >/dev/null 2>&1; then
  echo "ERROR: cargo is required." >&2
  exit 127
fi

echo "WARNING: this runner executes tests that demonstrate intentionally broken"
echo "research constructions. The crate is quarantined and must not be used"
echo "by production packages. No production attack or algorithm break is tested."
echo

run_test() {
  local package="$1"
  local filter="$2"
  printf '\n=== %s :: %s ===\n' "$package" "$filter"
  cargo test --locked -p "$package" "$filter" -- --nocapture
}

# HDC crypto crate: linear tag, one-share recovery, rotation commitment,
# shared-mask relation leakage/even-count mismatch, and context-key collision.
run_test symthaea-hdc-crypto legacy_attack_

# Cross-crate historical regressions documenting the same failures in
# consuming modules.
run_test symthaea-core legacy_attack_single_share_recovers_despite_k_three
run_test symthaea-soma legacy_attack_enumerates_quantized_sensor_context

echo
echo "HDC_ATTACK_FIXTURE_SUITE_COMPLETE"
echo "This confirms only that the quarantined reproductions execute."
