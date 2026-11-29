# CMAQ-067 — Joint acquisition–compute composition

This crate is the first executable structural slice for issue #14419.

It composes already-owned C065 acquisition decisions with already-owned C064 compute-allocation decisions. It does not schedule sensors, choose actions, update e-processes, allocate alpha, or authenticate external authorities.

## Run

    cargo +1.100.0 fmt --manifest-path research/cmaq-067/Cargo.toml -- --check
    cargo +1.100.0 test --manifest-path research/cmaq-067/Cargo.toml --locked
    cargo +1.100.0 clippy --manifest-path research/cmaq-067/Cargo.toml --locked --all-targets -- -D warnings

## Contract boundary

The validator checks structural identity, lowercase SHA-256 digest shape, exact integer-normalized action weights, declared cost/action budgets and externally supplied event-order stamps. Its composition digest is content-addressing, not a signature or proof of truth.

The caller must obtain authenticated receipts and a proof-reviewed conditional-null contract from the upstream evidence authorities. No output from this crate establishes sensor truth, independence, conditional exchangeability, filtration completeness, a statistical guarantee, or physical safety.

See JOINT_COMPOSITION.md for the theorem boundary and qualification protocol.
