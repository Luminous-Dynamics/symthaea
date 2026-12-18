//! Deterministic, dependency-free JSON export for finite Markov kernels.
//!
//! Probabilities are emitted as shortest-roundtrip decimal strings plus their
//! exact f64 bit patterns. Optional controller/schema/clock provenance is
//! supplied by the caller and is not inferred from the transition matrix.

use crate::MarkovKernel;
use std::collections::HashSet;
use std::error::Error;
use std::fmt::{Display, Formatter, Write as FmtWrite};
use std::hash::Hash;

/// Caller-supplied identity and timebase for the controller-induced kernel.
///
/// controller_digest must be an externally computed SHA-256 of the canonical
/// controller/policy artifact. This module does not compute or authenticate it.
#[derive(Debug, Clone, Copy)]
pub struct KernelArtifactProvenance<'a> {
    pub controller_id: &'a str,
    pub controller_digest: &'a str,
    pub controller_semantics: &'a str,
    pub state_schema: &'a str,
    pub clock_id: &'a str,
    pub clock_unit: &'a str,
    pub clock_origin: &'a str,
    pub environment_id: &'a str,
    pub environment_digest: &'a str,
    pub data_epoch: &'a str,
    pub calibration_data_digest: &'a str,
    pub target_state_indices: &'a [usize],
}

/// Errors raised when a kernel cannot be represented as a stable export.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArtifactExportError {
    EmptyInitialStateSet,
    InitialStateOutOfBounds { index: usize, state_count: usize },
    DuplicateInitialState { index: usize },
    DuplicateRenderedStateId { id: String },
    InvalidProbability { row: usize, column: usize },
    NonStochasticRow { row: usize },
    MissingProvenanceField { field: &'static str },
    InvalidControllerDigest,
    InvalidEnvironmentDigest,
    InvalidCalibrationDataDigest,
    EmptyTargetSet,
    TargetStateOutOfBounds { index: usize, state_count: usize },
    DuplicateTargetState { index: usize },
}

impl Display for ArtifactExportError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyInitialStateSet => write!(f, "initial state set must not be empty"),
            Self::InitialStateOutOfBounds { index, state_count } => write!(
                f, "initial state index {index} is out of bounds for {state_count} states"
            ),
            Self::DuplicateInitialState { index } => write!(f, "duplicate initial state index {index}"),
            Self::DuplicateRenderedStateId { id } => write!(f, "state display IDs are not unique: {id:?}"),
            Self::InvalidProbability { row, column } => write!(f, "kernel probability at [{row}, {column}] is invalid"),
            Self::NonStochasticRow { row } => write!(f, "kernel row {row} is not stochastic within tolerance"),
            Self::MissingProvenanceField { field } => write!(f, "provenance field {field} must not be empty"),
            Self::InvalidControllerDigest => write!(f, "controller digest must be 64 lowercase hexadecimal characters"),
            Self::InvalidEnvironmentDigest => write!(f, "environment digest must be 64 lowercase hexadecimal characters"),
            Self::InvalidCalibrationDataDigest => write!(f, "calibration data digest must be 64 lowercase hexadecimal characters"),
            Self::EmptyTargetSet => write!(f, "target state set must not be empty"),
            Self::TargetStateOutOfBounds { index, state_count } => write!(
                f, "target state index {index} is out of bounds for {state_count} states"
            ),
            Self::DuplicateTargetState { index } => write!(f, "duplicate target state index {index}"),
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
            c if (c as u32) < 0x20 => { let _ = write!(out, "\\u{:04x}", c as u32); }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn nonempty(value: &str, field: &'static str) -> Result<(), ArtifactExportError> {
    if value.trim().is_empty() {
        Err(ArtifactExportError::MissingProvenanceField { field })
    } else {
        Ok(())
    }
}

fn validate_provenance(
    provenance: &KernelArtifactProvenance<'_>,
    state_count: usize,
) -> Result<Vec<usize>, ArtifactExportError> {
    nonempty(provenance.controller_id, "controller_id")?;
    nonempty(provenance.controller_semantics, "controller_semantics")?;
    nonempty(provenance.state_schema, "state_schema")?;
    nonempty(provenance.clock_id, "clock_id")?;
    nonempty(provenance.clock_unit, "clock_unit")?;
    nonempty(provenance.clock_origin, "clock_origin")?;
    nonempty(provenance.environment_id, "environment_id")?;
    nonempty(provenance.data_epoch, "data_epoch")?;

    if provenance.controller_digest.len() != 64
        || !provenance.controller_digest.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return Err(ArtifactExportError::InvalidControllerDigest);
    }
    if provenance.environment_digest.len() != 64
        || !provenance.environment_digest.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return Err(ArtifactExportError::InvalidEnvironmentDigest);
    }
    if provenance.calibration_data_digest.len() != 64
        || !provenance.calibration_data_digest.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return Err(ArtifactExportError::InvalidCalibrationDataDigest);
    }
    if provenance.target_state_indices.is_empty() {
        return Err(ArtifactExportError::EmptyTargetSet);
    }

    let mut targets = provenance.target_state_indices.to_vec();
    targets.sort_unstable();
    let mut seen = HashSet::with_capacity(targets.len());
    for &index in &targets {
        if index >= state_count {
            return Err(ArtifactExportError::TargetStateOutOfBounds { index, state_count });
        }
        if !seen.insert(index) {
            return Err(ArtifactExportError::DuplicateTargetState { index });
        }
    }
    Ok(targets)
}

/// Export a validated kernel without caller-supplied controller provenance.
pub fn export_kernel_json<S>(
    kernel: &MarkovKernel<S>,
    initial_state_indices: &[usize],
) -> Result<String, ArtifactExportError>
where
    S: Display + Eq + Hash,
{
    export_kernel_json_inner(kernel, initial_state_indices, None)
}

/// Export a kernel with controller, state-schema, target-set and clock identity.
///
/// The caller must supply a trusted externally computed controller digest.
/// Target indices are converted to the stable rendered state IDs.
pub fn export_kernel_json_with_provenance<S>(
    kernel: &MarkovKernel<S>,
    initial_state_indices: &[usize],
    provenance: &KernelArtifactProvenance<'_>,
) -> Result<String, ArtifactExportError>
where
    S: Display + Eq + Hash,
{
    export_kernel_json_inner(kernel, initial_state_indices, Some(provenance))
}

fn export_kernel_json_inner<S>(
    kernel: &MarkovKernel<S>,
    initial_state_indices: &[usize],
    provenance: Option<&KernelArtifactProvenance<'_>>,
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

    let targets = match provenance {
        Some(p) => Some(validate_provenance(p, state_count)?),
        None => None,
    };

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
    out.push_str("],\n  \"provenance\": ");

    if let (Some(p), Some(target_indices)) = (provenance, targets.as_ref()) {
        out.push_str("{\"controller_id\": ");
        json_string(p.controller_id, &mut out);
        out.push_str(", \"controller_digest\": ");
        json_string(p.controller_digest, &mut out);
        out.push_str(", \"controller_semantics\": ");
        json_string(p.controller_semantics, &mut out);
        out.push_str(", \"state_schema\": ");
        json_string(p.state_schema, &mut out);
        out.push_str(", \"clock_id\": ");
        json_string(p.clock_id, &mut out);
        out.push_str(", \"clock_unit\": ");
        json_string(p.clock_unit, &mut out);
        out.push_str(", \"clock_origin\": ");
        json_string(p.clock_origin, &mut out);
        out.push_str(", \"environment_id\": ");
        json_string(p.environment_id, &mut out);
        out.push_str(", \"environment_digest\": ");
        json_string(p.environment_digest, &mut out);
        out.push_str(", \"data_epoch\": ");
        json_string(p.data_epoch, &mut out);
        out.push_str(", \"calibration_data_digest\": ");
        json_string(p.calibration_data_digest, &mut out);
        out.push_str(", \"target_state_ids\": [");
        for (i, index) in target_indices.iter().enumerate() {
            if i > 0 { out.push_str(", "); }
            json_string(&state_ids[*index], &mut out);
        }
        out.push_str("]}");
    } else {
        out.push_str("null");
    }
    out.push_str(",\n  \"rows\": [\n");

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

    const DIGEST: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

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

    fn demo_provenance<'a>(targets: &'a [usize]) -> KernelArtifactProvenance<'a> {
        KernelArtifactProvenance {
            controller_id: "controller-demo",
            controller_digest: DIGEST,
            controller_semantics: "state_conditioned_memoryless_policy",
            state_schema: "DemoWorldState.v1",
            clock_id: "demo-clock-v1",
            clock_unit: "tick",
            clock_origin: "episode_start_monotonic",
            environment_id: "sim-world-layout-01",
            environment_digest: DIGEST,
            data_epoch: "calibration-epoch-2026-12-18-a",
            calibration_data_digest: DIGEST,
            target_state_indices: targets,
        }
    }

    #[test]
    fn provenance_binds_controller_schema_clock_and_target_ids() {
        let kernel = MarkovKernel::new(vec!["s0", "goal"], vec![vec![0.5,0.5],vec![0.0,1.0]])
            .expect("valid kernel");
        let initial = [0];
        let targets = [1];
        let provenance = demo_provenance(&targets);
        let json = export_kernel_json_with_provenance(&kernel, &initial, &provenance)
            .expect("export succeeds");
        assert!(json.contains("\"controller_digest\""));
        assert!(json.contains("\"state_schema\": \"DemoWorldState.v1\""));
        assert!(json.contains("\"target_state_ids\": [\"goal\"]"));
        assert!(json.contains("\"environment_id\": \"sim-world-layout-01\""));
        assert!(json.contains("\"data_epoch\": \"calibration-epoch-2026-12-18-a\""));
        assert!(json.contains("\"calibration_data_digest\""));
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

    #[test]
    fn rejects_invalid_controller_digest_and_target_set() {
        let kernel = MarkovKernel::new(vec!["s0", "goal"], vec![vec![0.5,0.5],vec![0.0,1.0]])
            .expect("valid kernel");
        let targets = [1];
        let mut provenance = demo_provenance(&targets);
        provenance.controller_digest = "not-a-digest";
        assert!(matches!(
            export_kernel_json_with_provenance(&kernel, &[0], &provenance),
            Err(ArtifactExportError::InvalidControllerDigest)
        ));
        let no_targets: [usize; 0] = [];
        let provenance = demo_provenance(&no_targets);
        assert!(matches!(
            export_kernel_json_with_provenance(&kernel, &[0], &provenance),
            Err(ArtifactExportError::EmptyTargetSet)
        ));
        let mut provenance = demo_provenance(&targets);
        provenance.environment_digest = "bad";
        assert!(matches!(
            export_kernel_json_with_provenance(&kernel, &[0], &provenance),
            Err(ArtifactExportError::InvalidEnvironmentDigest)
        ));
        let mut provenance = demo_provenance(&targets);
        provenance.calibration_data_digest = "bad";
        assert!(matches!(
            export_kernel_json_with_provenance(&kernel, &[0], &provenance),
            Err(ArtifactExportError::InvalidCalibrationDataDigest)
        ));
        let mut provenance = demo_provenance(&targets);
        provenance.data_epoch = "";
        assert!(matches!(
            export_kernel_json_with_provenance(&kernel, &[0], &provenance),
            Err(ArtifactExportError::MissingProvenanceField { field: "data_epoch" })
        ));
    }
}
