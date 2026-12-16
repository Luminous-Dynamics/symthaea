#!/usr/bin/env bash
set -euo pipefail

# Targeted checks that deliberately avoid Cargo workspace metadata.
# The repository-wide Cargo workflows remain independently required.
rustfmt --edition 2024 --check \
  src/brain/social_calibration.rs \
  src/brain/social_coherence.rs
rustfmt --edition 2024 --config skip_children=true --check src/brain/mod.rs

tmpdir="$(mktemp -d)"
trap 'rm -rf "$tmpdir"' EXIT

rustc --edition=2024 --deny warnings --test \
  src/brain/social_calibration.rs \
  -o "$tmpdir/social-calibration-tests"

"$tmpdir/social-calibration-tests"
