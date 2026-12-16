//! Isolated tests for the production PLE protocol bridge source.
//!
//! This nested Cargo workspace imports the actual bridge lib.rs while avoiding
//! root workspace member discovery. It validates the Rust protocol boundary,
//! not a complete WebSocket/model harness.

#[path = "../../../crates/bridges/symthaea-ple-bridge/src/lib.rs"]
pub mod ple;
