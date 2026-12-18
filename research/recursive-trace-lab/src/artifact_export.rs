//! Deterministic, dependency-free JSON export for finite Markov kernels.
//!
//! Probabilities are emitted as shortest-roundtrip decimal strings plus their
//! exact f64 bit patterns. A downstream rationalizer verifies each decimal
//! parses back to the same bits before constructing an exact rational manifest.

use crate::MarkovKernel;
use std::collections::HashSet;
use std::error::Error;
use std::fmt::{Display, Formatter, Write as FmtWrite};
use std::hash::Hash;

/// Errors raised when a kernel cannot be represented as a stable export.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArtifactExportError {
    EmptyInitialStateSet,
    InitialStateOutOfBounds { index: usize, state_count: usize },
    DuplicateInitialState { index: usize },
    DuplicateRenderedStateId { id: String },
    InvalidProbability { row: usize, column: usize },
    NonStochasticRow { row: usize },
}

impl Display for ArtifactExportError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyInitialStateSet => write!(f, "initial state set must not be empty"),
            Self::InitialStateOutOfBounds { index, state_count } => write!(
                f,
                "initial state index {index} is out of bounds for {state_count} states"
            ),
            Self::DuplicateInitialState { index } => {
                write!(f, "duplicate initial state index {index}")
            }
            Self::DuplicateRenderedStateId { id } => {
                write!(f, "state display IDs are not unique: {id:?}")
            }
            Self::InvalidProbability { row, column } => {
                write!(f, "kernel probability at [{row}, {column}] is invalid")
            }
            Self::NonStochasticRow { row } => {
                write!(f, "kernel row {row} is not stochastic within tolerance")
            }
        }
    }
}

impl Error for ArtifactExportError {}

fn json_string(value: &str, out: &mut String) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Export a kernel and initial-state indices as stable JSON.
///
/// State identifiers use their Display representation and must be unique.
/// Probabilities are strings, avoiding a second JSON-number rounding step.
/// Each decimal spelling is bound to its exact binary64 bits.
///
/// This does not claim the decimal row sums are exactly one. The downstream
/// importer must rationalize and normalize each row, reporting the delta.
pub fn export_kernel_json<S>(
    kernel: &MarkovKernel<S>,
    initial_state_indices: &[usize],
) -> Result<String, ArtifactExportError>
where
    S: Display + Eq + Hash,
{
    if initial_state_indices.is_empty() {
        return Err(ArtifactExportError::EmptyInitialStateSet);
    }

    let state_count = kernel.state_count();
    let mut initial = initial_state_indices.to_vec();
    initial.sort_unstable();
    let mut seen_initial = HashSet::with_capacity(initial.len());
    for &index in &initial {
        if index >= state_count {
            return Err(ArtifactExportError::InitialStateOutOfBounds { index, state_count });
        }
        if !seen_initial.insert(index) {
            return Err(ArtifactExportError::DuplicateInitialState { index });
        }
    }

    let state_ids: Vec<String> = kernel.states().iter().map(ToString::to_string).collect();
    let mut seen_ids = HashSet::with_capacity(state_ids.len());
    for id in &state_ids {
        if !seen_ids.insert(id.clone()) {
            return Err(ArtifactExportError::DuplicateRenderedStateId { id: id.clone() });
        }
    }

    let mut out = String::new();
    out.push_str("{\n  \"format\": \"rtl.rust_kernel_export.v1\",\n");
    out.push_str("  \"probability_encoding\": \"f64_shortest_roundtrip_decimal\",\n");
    out.push_str("  \"state_ids\": [");
    for (i, id) in state_ids.iter().enumerate() {
        if i > 0 { out.push_str(", "); }
        json_string(id, &mut out);
    }
    out.push_str("],\n  \"initial_state_indices\": [");
    for (i, index) in initial.iter().enumerate() {
        if i > 0 { out.push_str(", "); }
        let _ = write!(out, "{index}");
    }
    out.push_str("],\n  \"rows\": [\n");

    for (row_index, row) in kernel.transitions().iter().enumerate() {
        let mut sum = 0.0_f64;
        for (column_index, probability) in row.iter().copied().enumerate() {
            if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
                return Err(ArtifactExportError::InvalidProbability { row: row_index, column: column_index });
            }
            sum += probability;
        }
        if !sum.is_finite() || (sum - 1.0).abs() > crate::STOCHASTIC_TOLERANCE {
            return Err(ArtifactExportError::NonStochasticRow { row: row_index });
        }

        out.push_str("    { \"source_state\": ");
        json_string(&state_ids[row_index], &mut out);
        out.push_str(", \"transitions\": [");
        for (column_index, probability) in row.iter().copied().enumerate() {
            if column_index > 0 { out.push_str(", "); }
            out.push_str("{\"next_state\": ");
            json_string(&state_ids[column_index], &mut out);
            out.push_str(", \"probability_decimal\": ");
            json_string(&probability.to_string(), &mut out);
            let _ = write!(out, ", \"f64_bits\": \"0x{:016x}\"}}", probability.to_bits());
        }
        out.push_str("]}");
        if row_index + 1 < state_count { out.push(','); }
        out.push('\n');
    }
    out.push_str("  ]\n}\n");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exports_roundtrip_probabilities_and_stable_state_ids() {
        let kernel = MarkovKernel::new(
            vec!["state-\"a", "state-b"],
            vec![vec![0.1, 0.9], vec![0.25, 0.75]],
        ).expect("valid kernel");
        let json = export_kernel_json(&kernel, &[1, 0]).expect("export succeeds");
        assert!(json.contains("\\\"a"));
        assert!(json.contains("\"probability_decimal\": \"0.1\""));
        assert!(json.contains("\"f64_bits\": \"0x3fb999999999999a\""));
        assert!(json.contains("\"initial_state_indices\": [0, 1]"));
    }

    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    struct SameDisplay(u8);

    impl Display for SameDisplay {
        fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            write!(f, "same-id")
        }
    }

    #[test]
    fn rejects_duplicate_rendered_state_ids() {
        let kernel = MarkovKernel::new(
            vec![SameDisplay(1), SameDisplay(2)],
            vec![vec![1.0,0.0],vec![0.0,1.0]],
        ).expect("distinct values by Eq");
        assert!(matches!(
            export_kernel_json(&kernel, &[0]),
            Err(ArtifactExportError::DuplicateRenderedStateId { .. })
        ));
    }

    #[test]
    fn rejects_duplicate_initial_states() {
        let kernel = MarkovKernel::new(vec![0,1], vec![vec![1.0,0.0],vec![0.0,1.0]])
            .expect("valid kernel");
        assert!(matches!(
            export_kernel_json(&kernel, &[0,0]),
            Err(ArtifactExportError::DuplicateInitialState { index: 0 })
        ));
    }
}
