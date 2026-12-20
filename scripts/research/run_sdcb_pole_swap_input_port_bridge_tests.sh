#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python3 "$repo_root/scripts/research/validate_sdcb_pole_swap_input_port_bridge.py"

work_dir="$(mktemp -d)"
trap 'rm -rf "$work_dir"' EXIT

rustc --edition=2024 --test \
  "$repo_root/scripts/research/sdcb_pole_swap_input_port_bridge.rs" \
  -o "$work_dir/sdcb-pole-swap-input-port-bridge-tests"

"$work_dir/sdcb-pole-swap-input-port-bridge-tests" --test-threads=1
