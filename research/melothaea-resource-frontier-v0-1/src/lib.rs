//! Bounded reference evaluator for multi-resource active-listening policies.
//!
//! Evaluates a finite caller-supplied set of complete policy-path enumerations.
//! It does not generate policies, estimate likelihoods, execute measurements,
//! or authenticate external receipts.
//!
//! Unknown resource telemetry is represented as None, never as zero. Each
//! declared hard limit is checked independently on every terminal path.
//! Failed, cancelled, rejected and partial attempts retain their resource use.

use std::collections::BTreeSet;
use std::error::Error;
use std::fmt;

const PROBABILITY_TOLERANCE: f64 = 1.0e-9;
const MAX_POLICIES: usize = 256;
const MAX_PATHS_PER_POLICY: usize = 4_096;
const MAX_TOTAL_PATHS: usize = 65_536;
const MAX_ATTEMPTS_PER_PATH: usize = 256;
const SHA256_HEX_LENGTH: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ResourceDimension {
    WallTimeMs,
    CpuTimeMs,
    PeakMemoryBytes,
    GpuMemoryBytes,
    EnergyMj,
    HumanReviewMs,
}

impl ResourceDimension {
    pub const ALL: [Self; 6] = [
        Self::WallTimeMs,
        Self::CpuTimeMs,
        Self::PeakMemoryBytes,
        Self::GpuMemoryBytes,
        Self::EnergyMj,
        Self::HumanReviewMs,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WallTimeMs => "wall_time_ms",
            Self::CpuTimeMs => "cpu_time_ms",
            Self::PeakMemoryBytes => "peak_memory_bytes",
            Self::GpuMemoryBytes => "gpu_memory_bytes",
            Self::EnergyMj => "energy_mj",
            Self::HumanReviewMs => "human_review_ms",
        }
    }
}

/// None means not measured or unsupported. A known zero must be Some(0).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ResourceVectorV1 {
    pub wall_time_ms: Option<u64>,
    pub cpu_time_ms: Option<u64>,
    pub peak_memory_bytes: Option<u64>,
    pub gpu_memory_bytes: Option<u64>,
    pub energy_mj: Option<u64>,
    pub human_review_ms: Option<u64>,
}

impl ResourceVectorV1 {
    pub const fn zero() -> Self {
        Self {
            wall_time_ms: Some(0),
            cpu_time_ms: Some(0),
            peak_memory_bytes: Some(0),
            gpu_memory_bytes: Some(0),
            energy_mj: Some(0),
            human_review_ms: Some(0),
        }
    }

    pub const fn get(self, dimension: ResourceDimension) -> Option<u64> {
        match dimension {
            ResourceDimension::WallTimeMs => self.wall_time_ms,
            ResourceDimension::CpuTimeMs => self.cpu_time_ms,
            ResourceDimension::PeakMemoryBytes => self.peak_memory_bytes,
            ResourceDimension::GpuMemoryBytes => self.gpu_memory_bytes,
            ResourceDimension::EnergyMj => self.energy_mj,
            ResourceDimension::HumanReviewMs => self.human_review_ms,
        }
    }

    fn checked_add(self, other: Self) -> Result<Self, FrontierError> {
        Ok(Self {
            wall_time_ms: checked_add_dimension(self.wall_time_ms, other.wall_time_ms)?,
            cpu_time_ms: checked_add_dimension(self.cpu_time_ms, other.cpu_time_ms)?,
            // These are peak counters across the sequential attempts in this path.
            peak_memory_bytes: checked_max_dimension(self.peak_memory_bytes, other.peak_memory_bytes),
            gpu_memory_bytes: checked_max_dimension(self.gpu_memory_bytes, other.gpu_memory_bytes),
            energy_mj: checked_add_dimension(self.energy_mj, other.energy_mj)?,
            human_review_ms: checked_add_dimension(self.human_review_ms, other.human_review_ms)?,
        })
    }
}

fn checked_max_dimension(left: Option<u64>, right: Option<u64>) -> Option<u64> {
    match (left, right) {
        (Some(left), Some(right)) => Some(left.max(right)),
        _ => None,
    }
}

fn checked_add_dimension(
    left: Option<u64>,
    right: Option<u64>,
) -> Result<Option<u64>, FrontierError> {
    match (left, right) {
        (Some(left), Some(right)) => left
            .checked_add(right)
            .map(Some)
            .ok_or(FrontierError::ResourceArithmeticOverflow),
        _ => Ok(None),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttemptDispositionV1 {
    Completed,
    Partial,
    Failed,
    Cancelled,
    Rejected,
}

/// Receipt digest syntax is checked here; authentication remains external.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttemptResourceReceiptV1 {
    pub attempt_id: String,
    pub action_id: String,
    pub disposition: AttemptDispositionV1,
    pub receipt_sha256: String,
    pub resource_use: ResourceVectorV1,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TerminalPathV1 {
    pub path_id: String,
    /// Positive conditional probability; all listed paths must sum to one.
    pub probability: f64,
    pub terminal_risk: f64,
    /// Includes completed, partial, failed, cancelled and rejected attempts.
    pub attempts: Vec<AttemptResourceReceiptV1>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PolicyCandidateV1 {
    pub policy_id: String,
    /// False means the supplied terminal paths are not exhaustive.
    pub path_enumeration_complete: bool,
    pub terminal_paths: Vec<TerminalPathV1>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResourceFrontierRequestV1 {
    /// Some(limit) is a hard constraint; None is unconstrained.
    pub hard_limits: ResourceVectorV1,
    /// Every candidate must measure each selected Pareto dimension.
    pub pareto_dimensions: Vec<ResourceDimension>,
    pub policies: Vec<PolicyCandidateV1>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeasibilityV1 {
    Feasible,
    Infeasible,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViolationKindV1 {
    HardLimitExceeded,
    RequiredMeasurementMissing,
    PathEnumerationIncomplete,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConstraintViolationV1 {
    pub path_id: Option<String>,
    pub dimension: Option<ResourceDimension>,
    pub kind: ViolationKindV1,
    pub observed: Option<u64>,
    pub limit: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrontierEligibilityV1 {
    Eligible,
    FeasibilityNotProven,
    ParetoTelemetryIncomplete,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PolicyEvaluationV1 {
    pub policy_id: String,
    pub feasibility: FeasibilityV1,
    /// None when the terminal path enumeration is incomplete.
    pub expected_terminal_risk: Option<f64>,
    /// A dimension is None if any enumerated path lacks its telemetry.
    pub worst_case_resource_use: ResourceVectorV1,
    pub violations: Vec<ConstraintViolationV1>,
    pub frontier_eligibility: FrontierEligibilityV1,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResourceFrontierReportV1 {
    pub schema_version: &'static str,
    /// Sorted evaluations; this evaluator deliberately selects no single winner.
    pub evaluations: Vec<PolicyEvaluationV1>,
    /// Exact frontier over the supplied finite candidate universe.
    pub pareto_frontier: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrontierError {
    InvalidRequest(&'static str),
    DuplicateIdentifier(&'static str),
    TooManyItems(&'static str),
    InvalidDigest,
    InvalidProbability,
    InvalidRisk,
    ProbabilityNotNormalized,
    ResourceArithmeticOverflow,
}

impl fmt::Display for FrontierError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRequest(reason) => write!(formatter, "invalid frontier request: {reason}"),
            Self::DuplicateIdentifier(field) => write!(formatter, "duplicate identifier in {field}"),
            Self::TooManyItems(field) => write!(formatter, "too many items in {field}"),
            Self::InvalidDigest => write!(formatter, "receipt digest must be lowercase SHA-256"),
            Self::InvalidProbability => write!(formatter, "path probability must be finite and positive"),
            Self::InvalidRisk => write!(formatter, "terminal risk must be finite and non-negative"),
            Self::ProbabilityNotNormalized => write!(formatter, "terminal path probabilities must sum to one"),
            Self::ResourceArithmeticOverflow => write!(formatter, "resource sum overflow"),
        }
    }
}

impl Error for FrontierError {}

fn valid_identifier(value: &str) -> bool {
    !value.trim().is_empty()
}

fn valid_sha256(value: &str) -> bool {
    value.len() == SHA256_HEX_LENGTH
        && value.bytes().all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn validate_request(request: &ResourceFrontierRequestV1) -> Result<(), FrontierError> {
    if request.policies.is_empty() {
        return Err(FrontierError::InvalidRequest("at least one policy is required"));
    }
    if request.policies.len() > MAX_POLICIES {
        return Err(FrontierError::TooManyItems("policies"));
    }
    if request.pareto_dimensions.is_empty() {
        return Err(FrontierError::InvalidRequest("at least one Pareto dimension is required"));
    }

    let mut dimensions = BTreeSet::new();
    for dimension in &request.pareto_dimensions {
        if !dimensions.insert(*dimension) {
            return Err(FrontierError::DuplicateIdentifier("Pareto dimensions"));
        }
    }

    let mut policy_ids = BTreeSet::new();
    let mut total_paths = 0usize;
    for policy in &request.policies {
        if !valid_identifier(&policy.policy_id) {
            return Err(FrontierError::InvalidRequest("policy_id must be non-empty"));
        }
        if !policy_ids.insert(policy.policy_id.as_str()) {
            return Err(FrontierError::DuplicateIdentifier("policy_id"));
        }
        if policy.terminal_paths.is_empty() {
            return Err(FrontierError::InvalidRequest("each policy needs a terminal path"));
        }
        if policy.terminal_paths.len() > MAX_PATHS_PER_POLICY {
            return Err(FrontierError::TooManyItems("terminal paths per policy"));
        }
        total_paths = total_paths
            .checked_add(policy.terminal_paths.len())
            .ok_or(FrontierError::TooManyItems("terminal paths"))?;
        if total_paths > MAX_TOTAL_PATHS {
            return Err(FrontierError::TooManyItems("total terminal paths"));
        }

        let mut path_ids = BTreeSet::new();
        let mut probability_total = 0.0f64;
        let mut ordered_paths: Vec<&TerminalPathV1> = policy.terminal_paths.iter().collect();
        ordered_paths.sort_by(|left, right| left.path_id.cmp(&right.path_id));
        for path in ordered_paths {
            if !valid_identifier(&path.path_id) {
                return Err(FrontierError::InvalidRequest("path_id must be non-empty"));
            }
            if !path_ids.insert(path.path_id.as_str()) {
                return Err(FrontierError::DuplicateIdentifier("path_id"));
            }
            if !path.probability.is_finite() || path.probability <= 0.0 || path.probability > 1.0 {
                return Err(FrontierError::InvalidProbability);
            }
            if !path.terminal_risk.is_finite() || path.terminal_risk < 0.0 {
                return Err(FrontierError::InvalidRisk);
            }
            probability_total += path.probability;
            if !probability_total.is_finite() {
                return Err(FrontierError::InvalidProbability);
            }
            if path.attempts.len() > MAX_ATTEMPTS_PER_PATH {
                return Err(FrontierError::TooManyItems("attempts per path"));
            }

            let mut attempt_ids = BTreeSet::new();
            let mut receipt_digests = BTreeSet::new();
            for attempt in &path.attempts {
                if !valid_identifier(&attempt.attempt_id) || !valid_identifier(&attempt.action_id) {
                    return Err(FrontierError::InvalidRequest("attempt_id and action_id must be non-empty"));
                }
                if !attempt_ids.insert(attempt.attempt_id.as_str()) {
                    return Err(FrontierError::DuplicateIdentifier("attempt_id within path"));
                }
                if !valid_sha256(&attempt.receipt_sha256) {
                    return Err(FrontierError::InvalidDigest);
                }
                if !receipt_digests.insert(attempt.receipt_sha256.as_str()) {
                    return Err(FrontierError::DuplicateIdentifier("receipt_sha256 within path"));
                }
            }
        }
        if (probability_total - 1.0).abs() > PROBABILITY_TOLERANCE {
            return Err(FrontierError::ProbabilityNotNormalized);
        }
    }
    Ok(())
}

fn sum_attempt_resources(
    attempts: &[AttemptResourceReceiptV1],
) -> Result<ResourceVectorV1, FrontierError> {
    let mut total = ResourceVectorV1::zero();
    for attempt in attempts {
        // Disposition never discounts consumption: unsuccessful attempts cost.
        total = total.checked_add(attempt.resource_use)?;
    }
    Ok(total)
}

fn worst_case_resource_use(paths: &[ResourceVectorV1]) -> ResourceVectorV1 {
    fn maximum(paths: &[ResourceVectorV1], dimension: ResourceDimension) -> Option<u64> {
        let mut maximum = 0u64;
        for path in paths {
            match path.get(dimension) {
                Some(value) => maximum = maximum.max(value),
                None => return None,
            }
        }
        Some(maximum)
    }

    ResourceVectorV1 {
        wall_time_ms: maximum(paths, ResourceDimension::WallTimeMs),
        cpu_time_ms: maximum(paths, ResourceDimension::CpuTimeMs),
        peak_memory_bytes: maximum(paths, ResourceDimension::PeakMemoryBytes),
        gpu_memory_bytes: maximum(paths, ResourceDimension::GpuMemoryBytes),
        energy_mj: maximum(paths, ResourceDimension::EnergyMj),
        human_review_ms: maximum(paths, ResourceDimension::HumanReviewMs),
    }
}

fn evaluate_policy(
    policy: &PolicyCandidateV1,
    hard_limits: ResourceVectorV1,
    pareto_dimensions: &[ResourceDimension],
) -> Result<(PolicyEvaluationV1, bool), FrontierError> {
    let mut expected_terminal_risk = 0.0f64;
    let mut path_resources = Vec::with_capacity(policy.terminal_paths.len());
    let mut violations = Vec::new();

    let mut ordered_paths: Vec<&TerminalPathV1> = policy.terminal_paths.iter().collect();
    ordered_paths.sort_by(|left, right| left.path_id.cmp(&right.path_id));
    for path in ordered_paths {
        expected_terminal_risk += path.probability * path.terminal_risk;
        if !expected_terminal_risk.is_finite() {
            return Err(FrontierError::InvalidRisk);
        }
        let resources = sum_attempt_resources(&path.attempts)?;
        for dimension in ResourceDimension::ALL {
            if let Some(limit) = hard_limits.get(dimension) {
                match resources.get(dimension) {
                    Some(observed) if observed > limit => violations.push(ConstraintViolationV1 {
                        path_id: Some(path.path_id.clone()),
                        dimension: Some(dimension),
                        kind: ViolationKindV1::HardLimitExceeded,
                        observed: Some(observed),
                        limit: Some(limit),
                    }),
                    Some(_) => {}
                    None => violations.push(ConstraintViolationV1 {
                        path_id: Some(path.path_id.clone()),
                        dimension: Some(dimension),
                        kind: ViolationKindV1::RequiredMeasurementMissing,
                        observed: None,
                        limit: Some(limit),
                    }),
                }
            }
        }
        path_resources.push(resources);
    }

    if !policy.path_enumeration_complete {
        violations.push(ConstraintViolationV1 {
            path_id: None,
            dimension: None,
            kind: ViolationKindV1::PathEnumerationIncomplete,
            observed: None,
            limit: None,
        });
    }

    let has_known_breach = violations.iter()
        .any(|v| v.kind == ViolationKindV1::HardLimitExceeded);
    let has_unknown = violations.iter().any(|v| matches!(
        v.kind,
        ViolationKindV1::RequiredMeasurementMissing | ViolationKindV1::PathEnumerationIncomplete
    ));
    let feasibility = if has_known_breach {
        FeasibilityV1::Infeasible
    } else if has_unknown {
        FeasibilityV1::Unknown
    } else {
        FeasibilityV1::Feasible
    };

    let expected_terminal_risk = policy
        .path_enumeration_complete
        .then_some(expected_terminal_risk);
    let worst_case_resource_use = worst_case_resource_use(&path_resources);
    let pareto_telemetry_complete = pareto_dimensions
        .iter()
        .all(|dimension| worst_case_resource_use.get(*dimension).is_some());
    let frontier_eligibility = if feasibility != FeasibilityV1::Feasible {
        FrontierEligibilityV1::FeasibilityNotProven
    } else if !pareto_telemetry_complete {
        FrontierEligibilityV1::ParetoTelemetryIncomplete
    } else {
        FrontierEligibilityV1::Eligible
    };

    Ok((
        PolicyEvaluationV1 {
            policy_id: policy.policy_id.clone(),
            feasibility,
            expected_terminal_risk,
            worst_case_resource_use,
            violations,
            frontier_eligibility,
        },
        pareto_telemetry_complete && feasibility == FeasibilityV1::Feasible,
    ))
}

fn dominates(
    left: &PolicyEvaluationV1,
    right: &PolicyEvaluationV1,
    dimensions: &[ResourceDimension],
) -> bool {
    let (Some(left_risk), Some(right_risk)) = (
        left.expected_terminal_risk,
        right.expected_terminal_risk,
    ) else {
        return false;
    };
    if left_risk > right_risk {
        return false;
    }
    let mut strictly_better = left_risk < right_risk;
    for dimension in dimensions {
        let (Some(left_value), Some(right_value)) = (
            left.worst_case_resource_use.get(*dimension),
            right.worst_case_resource_use.get(*dimension),
        ) else {
            return false;
        };
        if left_value > right_value {
            return false;
        }
        strictly_better |= left_value < right_value;
    }
    strictly_better
}

/// Compute the exact frontier over the supplied finite policy set only.
///
/// Candidates enter the frontier only after every declared hard constraint is
/// proven on every complete path and all selected Pareto dimensions are measured.
pub fn evaluate_resource_frontier(
    request: &ResourceFrontierRequestV1,
) -> Result<ResourceFrontierReportV1, FrontierError> {
    validate_request(request)?;

    let mut evaluations = Vec::with_capacity(request.policies.len());
    let mut eligible_ids = BTreeSet::new();
    for policy in &request.policies {
        let (evaluation, eligible) =
            evaluate_policy(policy, request.hard_limits, &request.pareto_dimensions)?;
        if eligible {
            eligible_ids.insert(evaluation.policy_id.clone());
        }
        evaluations.push(evaluation);
    }
    evaluations.sort_by(|left, right| left.policy_id.cmp(&right.policy_id));

    let eligible: Vec<&PolicyEvaluationV1> = evaluations.iter()
        .filter(|evaluation| eligible_ids.contains(&evaluation.policy_id))
        .collect();
    let mut pareto_frontier = Vec::new();
    for candidate in &eligible {
        let is_dominated = eligible.iter().any(|other| {
            other.policy_id != candidate.policy_id
                && dominates(other, candidate, &request.pareto_dimensions)
        });
        if !is_dominated {
            pareto_frontier.push(candidate.policy_id.clone());
        }
    }
    pareto_frontier.sort();

    Ok(ResourceFrontierReportV1 {
        schema_version: "mel-hear-021-vector-resource-frontier-v0.1",
        evaluations,
        pareto_frontier,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        AttemptDispositionV1, AttemptResourceReceiptV1, FeasibilityV1, FrontierEligibilityV1,
        FrontierError, PolicyCandidateV1, ResourceDimension, ResourceFrontierRequestV1,
        ResourceVectorV1, TerminalPathV1, ViolationKindV1, evaluate_resource_frontier,
    };

    fn resources(
        wall: Option<u64>, cpu: Option<u64>, host: Option<u64>,
        gpu: Option<u64>, energy: Option<u64>, review: Option<u64>,
    ) -> ResourceVectorV1 {
        ResourceVectorV1 {
            wall_time_ms: wall, cpu_time_ms: cpu, peak_memory_bytes: host,
            gpu_memory_bytes: gpu, energy_mj: energy, human_review_ms: review,
        }
    }

    fn attempt(id: &str, disposition: AttemptDispositionV1, resource_use: ResourceVectorV1)
        -> AttemptResourceReceiptV1 {
        AttemptResourceReceiptV1 {
            attempt_id: id.to_owned(),
            action_id: format!("action-{id}"),
            disposition,
            receipt_sha256: {
                let nibble = id.bytes().fold(0u8, |sum, byte| sum.wrapping_add(byte)) % 16;
                (b"0123456789abcdef"[usize::from(nibble)] as char).to_string().repeat(64)
            },
            resource_use,
        }
    }

    fn path(id: &str, probability: f64, risk: f64,
        attempts: Vec<AttemptResourceReceiptV1>) -> TerminalPathV1 {
        TerminalPathV1 {
            path_id: id.to_owned(), probability, terminal_risk: risk, attempts,
        }
    }

    fn policy(id: &str, paths: Vec<TerminalPathV1>) -> PolicyCandidateV1 {
        PolicyCandidateV1 {
            policy_id: id.to_owned(),
            path_enumeration_complete: true,
            terminal_paths: paths,
        }
    }

    fn request(policies: Vec<PolicyCandidateV1>) -> ResourceFrontierRequestV1 {
        ResourceFrontierRequestV1 {
            hard_limits: resources(Some(50), Some(100), Some(4096), Some(2048), None, Some(120)),
            pareto_dimensions: vec![
                ResourceDimension::WallTimeMs,
                ResourceDimension::CpuTimeMs,
                ResourceDimension::PeakMemoryBytes,
                ResourceDimension::GpuMemoryBytes,
                ResourceDimension::HumanReviewMs,
            ],
            policies,
        }
    }

    fn three_policies() -> Vec<PolicyCandidateV1> {
        vec![
            policy("balanced", vec![
                path("balanced-a", 0.6, 0.15, vec![attempt("balanced-a", AttemptDispositionV1::Completed,
                    resources(Some(20), Some(40), Some(1024), Some(512), None, Some(80)))]),
                path("balanced-b", 0.4, 0.25, vec![attempt("balanced-b", AttemptDispositionV1::Completed,
                    resources(Some(30), Some(65), Some(2048), Some(1024), None, Some(120)))]),
            ]),
            policy("lean", vec![
                path("lean-a", 0.5, 0.3, vec![attempt("lean-a", AttemptDispositionV1::Completed,
                    resources(Some(10), Some(20), Some(512), Some(256), None, Some(0)))]),
                path("lean-b", 0.5, 0.3, vec![attempt("lean-b", AttemptDispositionV1::Completed,
                    resources(Some(15), Some(30), Some(512), Some(256), None, Some(0)))]),
            ]),
            policy("low-risk-high-gpu-memory", vec![
                path("high-gpu-a", 0.6, 0.1, vec![attempt("high-gpu-a", AttemptDispositionV1::Completed,
                    resources(Some(20), Some(40), Some(2048), Some(4096), None, Some(5)))]),
                path("high-gpu-b", 0.4, 0.2, vec![attempt("high-gpu-b", AttemptDispositionV1::Completed,
                    resources(Some(25), Some(50), Some(2048), Some(4096), None, Some(5)))]),
            ]),
        ]
    }

    #[test]
    fn hard_gpu_cap_cannot_be_exchanged_for_lower_decision_risk() {
        let report = evaluate_resource_frontier(&request(three_policies())).unwrap();
        let high_gpu = report.evaluations.iter()
            .find(|evaluation| evaluation.policy_id == "low-risk-high-gpu-memory").unwrap();
        assert_eq!(high_gpu.feasibility, FeasibilityV1::Infeasible);
        assert!(high_gpu.violations.iter().any(|v|
            v.dimension == Some(ResourceDimension::GpuMemoryBytes)
                && v.kind == ViolationKindV1::HardLimitExceeded));
        assert_eq!(report.pareto_frontier, vec!["balanced", "lean"]);
    }

    #[test]
    fn risk_and_worst_case_resources_are_reported_separately() {
        let report = evaluate_resource_frontier(&request(three_policies())).unwrap();
        let balanced = report.evaluations.iter()
            .find(|evaluation| evaluation.policy_id == "balanced").unwrap();
        assert!((balanced.expected_terminal_risk.unwrap() - 0.19).abs() < 1.0e-12);
        assert_eq!(balanced.worst_case_resource_use.wall_time_ms, Some(30));
        assert_eq!(balanced.worst_case_resource_use.human_review_ms, Some(120));
        assert_eq!(balanced.worst_case_resource_use.energy_mj, None);
    }

    #[test]
    fn failed_attempts_are_not_treated_as_free() {
        let candidate = policy("failed-probe", vec![path("failed-path", 1.0, 0.2, vec![
            attempt("failed-attempt", AttemptDispositionV1::Failed,
                resources(Some(51), Some(5), Some(10), Some(0), None, Some(0))),
        ])]);
        let report = evaluate_resource_frontier(&request(vec![candidate])).unwrap();
        assert_eq!(report.evaluations[0].feasibility, FeasibilityV1::Infeasible);
        assert!(report.pareto_frontier.is_empty());
    }

    #[test]
    fn missing_required_telemetry_is_unknown_not_zero() {
        let mut input = request(vec![policy("unknown-energy", vec![path("path-a", 1.0, 0.1, vec![
            attempt("attempt-a", AttemptDispositionV1::Completed,
                resources(Some(10), Some(10), Some(10), Some(10), None, Some(0))),
        ])])]);
        input.hard_limits.energy_mj = Some(100);
        input.pareto_dimensions.push(ResourceDimension::EnergyMj);
        let report = evaluate_resource_frontier(&input).unwrap();
        assert_eq!(report.evaluations[0].feasibility, FeasibilityV1::Unknown);
        assert_eq!(report.evaluations[0].frontier_eligibility,
            FrontierEligibilityV1::FeasibilityNotProven);
        assert!(report.pareto_frontier.is_empty());
    }

    #[test]
    fn unmeasured_unconstrained_energy_stays_unknown_and_does_not_block() {
        let report = evaluate_resource_frontier(&request(vec![policy("no-energy-meter", vec![
            path("path-a", 1.0, 0.1, vec![attempt("attempt-a", AttemptDispositionV1::Completed,
                resources(Some(10), Some(10), Some(10), Some(10), None, Some(0)))]),
        ])])).unwrap();
        assert_eq!(report.evaluations[0].feasibility, FeasibilityV1::Feasible);
        assert_eq!(report.evaluations[0].worst_case_resource_use.energy_mj, None);
        assert_eq!(report.evaluations[0].frontier_eligibility, FrontierEligibilityV1::Eligible);
    }

    #[test]
    fn incomplete_path_enumeration_prevents_feasibility_certification() {
        let mut candidate = policy("partial-policy", vec![path("known-path", 1.0, 0.1, Vec::new())]);
        candidate.path_enumeration_complete = false;
        let report = evaluate_resource_frontier(&request(vec![candidate])).unwrap();
        assert_eq!(report.evaluations[0].feasibility, FeasibilityV1::Unknown);
        assert_eq!(report.evaluations[0].expected_terminal_risk, None);
        assert_eq!(report.evaluations[0].violations[0].kind,
            ViolationKindV1::PathEnumerationIncomplete);
    }

    #[test]
    fn output_is_deterministic_under_candidate_input_permutation() {
        let first = evaluate_resource_frontier(&request(three_policies())).unwrap();
        let mut reversed = three_policies();
        reversed.reverse();
        let second = evaluate_resource_frontier(&request(reversed)).unwrap();
        assert_eq!(first.pareto_frontier, second.pareto_frontier);
        assert_eq!(first.evaluations, second.evaluations);
    }

    #[test]
    fn duplicate_attempt_ids_within_a_path_reject() {
        let duplicated = vec![
            attempt("same", AttemptDispositionV1::Completed, ResourceVectorV1::zero()),
            attempt("same", AttemptDispositionV1::Failed, ResourceVectorV1::zero()),
        ];
        let input = request(vec![policy("duplicate-attempt", vec![
            path("path-a", 1.0, 0.1, duplicated),
        ])]);
        assert_eq!(evaluate_resource_frontier(&input),
            Err(FrontierError::DuplicateIdentifier("attempt_id within path")));
    }

    #[test]
    fn resource_sum_overflow_rejects() {
        let attempts = vec![
            attempt("attempt-a", AttemptDispositionV1::Completed,
                resources(Some(u64::MAX), Some(0), Some(0), Some(0), Some(0), Some(0))),
            attempt("attempt-b", AttemptDispositionV1::Completed,
                resources(Some(1), Some(0), Some(0), Some(0), Some(0), Some(0))),
        ];
        let input = request(vec![policy("overflow", vec![path("path-a", 1.0, 0.1, attempts)])]);
        assert_eq!(evaluate_resource_frontier(&input),
            Err(FrontierError::ResourceArithmeticOverflow));
    }

    #[test]
    fn invalid_probability_mass_rejects_without_renormalization() {
        let input = request(vec![policy("bad-mass", vec![
            path("path-a", 0.4, 0.1, Vec::new()),
            path("path-b", 0.4, 0.2, Vec::new()),
        ])]);
        assert_eq!(evaluate_resource_frontier(&input),
            Err(FrontierError::ProbabilityNotNormalized));
    }

    #[test]
    fn invalid_receipt_digest_rejects() {
        let mut candidate = policy("bad-digest", vec![path("path-a", 1.0, 0.1, vec![
            attempt("attempt-a", AttemptDispositionV1::Completed, ResourceVectorV1::zero()),
        ])]);
        candidate.terminal_paths[0].attempts[0].receipt_sha256 = "not-a-digest".to_owned();
        assert_eq!(evaluate_resource_frontier(&request(vec![candidate])),
            Err(FrontierError::InvalidDigest));
    }


    #[test]
    fn sequential_attempts_sum_time_but_take_peak_memory_maxima() {
        let candidate = policy("sequence", vec![path("path-a", 1.0, 0.1, vec![
            attempt("attempt-a", AttemptDispositionV1::Completed,
                resources(Some(10), Some(20), Some(100), Some(80), Some(5), Some(0))),
            attempt("attempt-b", AttemptDispositionV1::Failed,
                resources(Some(15), Some(30), Some(250), Some(60), Some(7), Some(2))),
        ])]);
        let report = evaluate_resource_frontier(&request(vec![candidate])).unwrap();
        let result = &report.evaluations[0].worst_case_resource_use;
        assert_eq!(result.wall_time_ms, Some(25));
        assert_eq!(result.cpu_time_ms, Some(50));
        assert_eq!(result.peak_memory_bytes, Some(250));
        assert_eq!(result.gpu_memory_bytes, Some(80));
        assert_eq!(result.energy_mj, Some(12));
    }

    #[test]
    fn terminal_path_input_order_does_not_change_report() {
        let original = three_policies();
        let first = evaluate_resource_frontier(&request(original.clone())).unwrap();
        let mut reversed = original;
        for candidate in &mut reversed {
            candidate.terminal_paths.reverse();
        }
        let second = evaluate_resource_frontier(&request(reversed)).unwrap();
        assert_eq!(first, second);
    }

    #[test]
    fn duplicate_receipt_digest_within_a_path_rejects_replay() {
        let mut candidate = policy("receipt-replay", vec![path("path-a", 1.0, 0.1, vec![
            attempt("attempt-a", AttemptDispositionV1::Completed, ResourceVectorV1::zero()),
            attempt("attempt-b", AttemptDispositionV1::Failed, ResourceVectorV1::zero()),
        ])]);
        candidate.terminal_paths[0].attempts[1].receipt_sha256 =
            candidate.terminal_paths[0].attempts[0].receipt_sha256.clone();
        assert_eq!(evaluate_resource_frontier(&request(vec![candidate])),
            Err(FrontierError::DuplicateIdentifier("receipt_sha256 within path")));
    }

    #[test]
    fn exactly_tied_frontier_candidates_are_both_preserved() {
        let mut candidates = three_policies();
        let mut tied = candidates.iter().find(|policy| policy.policy_id == "lean").unwrap().clone();
        tied.policy_id = "lean-tied".to_owned();
        candidates.push(tied);
        let report = evaluate_resource_frontier(&request(candidates)).unwrap();
        assert_eq!(report.pareto_frontier, vec!["balanced", "lean", "lean-tied"]);
    }
}
