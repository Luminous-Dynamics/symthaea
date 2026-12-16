#![forbid(unsafe_code)]

// Compile the real factor-graph crate source in an isolated workspace. This
// harness exists so its tests can run even if unrelated root-workspace member
// discovery is broken. It does not replace the production crate or its CI.
#[path = "../../../crates/domains/symthaea-factor-graph/src/lib.rs"]
mod factor_graph_implementation;

pub use factor_graph_implementation::{BPConfig, FactorGraph, exact};
