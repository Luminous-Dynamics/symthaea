# PEI-041 standalone Rust harness

This nested Cargo workspace compiles and runs the production PEI-041 module
while the repository root workspace has unrelated manifest-less historical
directories under repair.

It imports the actual source file at:

../../../crates/bridges/symthaea-sim-bridge/src/verification.rs

The harness supplies minimal compatibility fixtures for the simulation bridge
types used by PEI-041. It proves that the imported module compiles and its
unit tests execute against those fixtures. It does not prove that the complete
production sim-bridge crate builds or that the fixture can never drift from
the production types.

After workspace repairs land, the full package checks remain mandatory:

cargo fmt -p symthaea-sim-bridge -- --check
cargo test --locked -p symthaea-sim-bridge
cargo clippy --locked -p symthaea-sim-bridge --all-targets -- -D warnings
