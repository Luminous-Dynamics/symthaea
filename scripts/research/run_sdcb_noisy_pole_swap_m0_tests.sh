#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$repo_root"

python3 scripts/research/validate_sdcb_noisy_pole_swap_m0.py
rustc --edition=2024 --deny warnings --test \
  scripts/research/sdcb_noisy_pole_swap_m0.rs \
  -o /tmp/sdcb-noisy-pole-swap-m0-tests
/tmp/sdcb-noisy-pole-swap-m0-tests --test-threads=1
