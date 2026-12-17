#!/usr/bin/env bash
# Publicly reproducible subset of:
# "Binary-Field STARKs for Hyperdimensional Computing"
#
# Usage:
#   bash papers/theory-foundations/binius-hdc/reproduce.sh --public
#   bash papers/theory-foundations/binius-hdc/reproduce.sh --full
#
# --public runs the Binius benchmarks available in this public repository.
# --full checks for the separate full proof workspace (Winterfell XOR AIR and
# health-zkp integration). Those source paths are not present in the public
# standalone repository; in that case it exits 2 instead of silently claiming
# to reproduce the complete paper.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
HDC_BENCH="$REPO_ROOT/crates/hdc-zkp-bench"
FULL_ZKP_CORE="$REPO_ROOT/crates/mycelix-zkp-core"
HEALTH_ZKP="$REPO_ROOT/mycelix-health/crates/health-zkp"

MODE="${1:---public}"
case "$MODE" in
  --public)
    if [[ ! -f "$HDC_BENCH/Cargo.toml" ]]; then
      echo "ERROR: public HDC benchmark manifest not found: $HDC_BENCH/Cargo.toml" >&2
      exit 1
    fi
    if ! command -v cargo >/dev/null 2>&1; then
      echo "ERROR: cargo is required to run the public Binius benchmark." >&2
      exit 1
    fi

    echo "=== Public reproducible subset: Binius HDC benchmark ==="
    echo "Repository root: $REPO_ROOT"
    echo "Benchmark manifest: $HDC_BENCH/Cargo.toml"
    echo "This run measures Binius proofs; the Winterfell line printed by this"
    echo "crate is an analytic model, not a Winterfell prover/verifier run."
    (
      cd "$REPO_ROOT"
      RUSTFLAGS="-C target-cpu=native" cargo run --release --manifest-path "$HDC_BENCH/Cargo.toml"
    )
    echo
    echo "PUBLIC_SUBSET_COMPLETE"
    echo "NOT_REPRODUCED: full Winterfell XOR AIR/proof and health-zkp integration."
    echo "See PUBLIC_REPRODUCIBILITY.md for evidence boundaries."
    ;;

  --full)
    missing=()
    [[ -f "$FULL_ZKP_CORE/Cargo.toml" ]] || missing+=("$FULL_ZKP_CORE/Cargo.toml")
    [[ -f "$HEALTH_ZKP/Cargo.toml" ]] || missing+=("$HEALTH_ZKP/Cargo.toml")
    if (( ${#missing[@]} > 0 )); then
      echo "FULL_PAPER_REPRODUCTION_UNAVAILABLE" >&2
      echo "The full Winterfell XOR and health-attestation source paths are not present in this checkout:" >&2
      printf '  - %s\n' "${missing[@]}" >&2
      echo "The public stubs/mycelix-zkp-core is not a replacement for these proof backends." >&2
      echo "Run --public to reproduce the Binius subset, or provide the matching full-workspace checkout." >&2
      exit 2
    fi

    echo "=== Full proof-workspace reproduction ==="
    (
      cd "$REPO_ROOT"
      RUSTFLAGS="-C target-cpu=native" cargo run --release --manifest-path "$HDC_BENCH/Cargo.toml"
      cd "$FULL_ZKP_CORE"
      cargo test circuits::winterfell_xor::tests::test_benchmark_16384bit_xor \
        --lib --features backend-winterfell -- --ignored --nocapture
      cd "$HEALTH_ZKP"
      cargo test --test e2e_health_attestation --features verify-full \
        --target x86_64-unknown-linux-gnu -- --nocapture
      cd "$FULL_ZKP_CORE"
      cargo test --lib --features full
    )
    echo "FULL_PAPER_REPRODUCTION_COMPLETE"
    ;;

  -h|--help)
    sed -n '1,32p' "$0"
    ;;

  *)
    echo "Unknown mode: $MODE" >&2
    echo "Use --public or --full." >&2
    exit 64
    ;;
esac
