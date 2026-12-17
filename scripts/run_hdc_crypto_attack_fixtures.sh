#!/usr/bin/env bash
# Execute preserved attacks against explicitly quarantined HDC research code.
# This does not test or certify any production cryptographic construction.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

command -v python3 >/dev/null 2>&1 || {
  echo "ERROR: python3 is required for the assurance preflight." >&2
  exit 127
}
python3 scripts/validate_crypto_assurance.py --preflight --json

if [[ "${1:-}" == "--preflight" ]]; then
  echo "HDC_ATTACK_FIXTURE_PREFLIGHT_COMPLETE"
  exit 0
fi

command -v cargo >/dev/null 2>&1 || {
  echo "ERROR: cargo is required to execute the Rust demonstrations." >&2
  exit 127
}

echo "WARNING: these tests demonstrate intentionally broken, quarantined"
echo "research constructions. No production attack or algorithm break is tested."

run_test() {
  local package="$1"
  local filter="$2"
  printf '\n=== %s :: %s ===\n' "$package" "$filter"
  cargo test --locked -p "$package" "$filter" -- --nocapture
}

run_test symthaea-hdc-crypto legacy_attack_
run_test symthaea-core legacy_attack_single_share_recovers_despite_k_three
run_test symthaea-soma legacy_attack_enumerates_quantized_sensor_context

echo
echo "HDC_ATTACK_FIXTURE_SUITE_COMPLETE"
echo "This confirms only that the quarantined reproductions execute."
