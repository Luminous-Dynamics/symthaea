#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
work_dir="$(mktemp -d)"
trap 'rm -rf "$work_dir"' EXIT

python3 "$repo_root/scripts/research/validate_sdcb_pole_permutation_orbit_family.py"
rustfmt --edition 2024 --check "$repo_root/scripts/research/sdcb_pole_permutation_family.rs"
rustc --edition=2024 --deny warnings --test \
  "$repo_root/scripts/research/sdcb_pole_permutation_family.rs" \
  -o "$work_dir/sdcb-pole-permutation-family-tests"
"$work_dir/sdcb-pole-permutation-family-tests" --test-threads=1
