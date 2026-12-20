// Copyright (C) 2024-2026 Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
//! Exact finite-support risk bounds under a jointly qualified rectangular
//! first/raw-second-moment region.
//!
//! This module consumes a confidence-region receipt; it does not construct or
//! prove the upstream region's coverage. Its mathematical kernel enumerates
//! every primal vertex and independently enumerates dual polynomial vertices.
//! A numeric interval is returned only when exact primal and dual objectives
//! agree. All arithmetic reuses MEUB's checked rational type.

use super::meub_moment_ambiguity::{
    MeubEvidenceQualificationV1, MeubEvidenceReferenceV1, MeubMomentSupportPointV1, RationalV1,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use thiserror::Error;

pub const MEUB_MOMENT_REGION_INPUT_SCHEMA_V1: &str =
    "luminous.semi-bench.meub-moment-region-input.v1";
pub const MEUB_MOMENT_REGION_REPORT_SCHEMA_V1: &str =
    "luminous.semi-bench.meub-moment-region-report.v1";
pub const MEUB_MOMENT_REGION_MIN_SUPPORT_V1: usize = 3;
pub const MEUB_MOMENT_REGION_MAX_SUPPORT_V1: usize = 8;

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MeubMomentRegionInputV1 {
    pub schema: String,
    pub measurand_id: String,
    pub unit: String,
    pub squared_unit: String,
    pub objective_id: String,
    pub support: Vec<MeubMomentSupportPointV1>,
    pub mean_lower: RationalV1,
    pub mean_upper: RationalV1,
    pub raw_second_moment_lower: RationalV1,
    pub raw_second_moment_upper: RationalV1,
    pub support_evidence: Option<MeubEvidenceReferenceV1>,
    pub moment_region_evidence: Option<MeubEvidenceReferenceV1>,
    /// Explicitly records that the source receipt is a simultaneous joint
    /// region, not two unadjusted marginal intervals.
    pub joint_coverage_attested: bool,
    pub coverage_level: RationalV1,
    pub coverage_method_id: String,
    pub population_frame_id: String,
    pub population_frame_sha256: String,
    pub sampling_design_sha256: String,
    pub source_inventory_complete: bool,
    #[serde(default)]
    pub observed_outcomes: Vec<RationalV1>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum MeubMomentRegionStatusV1 {
    FeasibleExact,
    Indeterminate,
    InfeasibleInput,
    OutOfEnvelope,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MeubMomentWitnessV1 {
    pub masses: Vec<RationalV1>,
    pub mean: RationalV1,
    pub raw_second_moment: RationalV1,
    pub objective_value: RationalV1,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MeubMomentRegionDualCertificateV1 {
    /// Coefficients [a,b,c] for q(x)=a+b*x+c*x^2.
    pub polynomial_coefficients: [RationalV1; 3],
    /// Exact non-negative pointwise slack, in canonical support order.
    pub per_support_slacks: Vec<RationalV1>,
    /// Moment-region corner used by the dual support function.
    pub selected_mean: RationalV1,
    pub selected_raw_second_moment: RationalV1,
    pub dual_objective: RationalV1,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MeubMomentRegionReportV1 {
    pub schema: String,
    pub status: MeubMomentRegionStatusV1,
    pub measurand_id: String,
    pub unit: String,
    pub objective_id: String,
    pub canonical_support: Vec<RationalV1>,
    pub mean_lower: RationalV1,
    pub mean_upper: RationalV1,
    pub raw_second_moment_lower: RationalV1,
    pub raw_second_moment_upper: RationalV1,
    pub lower_bound: Option<RationalV1>,
    pub upper_bound: Option<RationalV1>,
    pub lower_witness: Option<MeubMomentWitnessV1>,
    pub upper_witness: Option<MeubMomentWitnessV1>,
    pub lower_dual_certificate: Option<MeubMomentRegionDualCertificateV1>,
    pub upper_dual_certificate: Option<MeubMomentRegionDualCertificateV1>,
    pub feasible_vertex_count: usize,
    pub reasons: Vec<String>,
    pub input_sha256: String,
    pub report_sha256: String,
}

#[derive(Debug, Error)]
pub enum MeubMomentRegionErrorV1 {
    #[error(transparent)]
    Rational(#[from] super::meub_moment_ambiguity::MeubMomentAmbiguityErrorV1),
    #[error("invalid MEUB moment-region input: {0}")]
    InvalidInput(String),
    #[error("exact rational arithmetic overflowed; no bound was produced")]
    ArithmeticOverflow,
    #[error("serialization failed: {0}")]
    Serialization(String),
    #[error("primal and dual exact optima could not be reconciled")]
    CertificateFailure,
}

#[derive(Clone, Debug)]
struct CanonicalSupportV1 {
    points: Vec<MeubMomentSupportPointV1>,
}

#[derive(Clone, Debug)]
struct PrimalVertexV1 {
    masses: Vec<RationalV1>,
    objective: RationalV1,
    mean: RationalV1,
    raw_second_moment: RationalV1,
}

#[derive(Clone, Copy, Debug)]
struct LinearConstraintV1 {
    coefficients: [RationalV1; 3],
    upper_bound: RationalV1,
}

fn zero_v1() -> RationalV1 {
    RationalV1::from_integer(0)
}

fn one_v1() -> RationalV1 {
    RationalV1::from_integer(1)
}

fn valid_sha256_v1(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn digest_serializable_v1<T: Serialize>(
    domain: &str,
    value: &T,
) -> Result<String, MeubMomentRegionErrorV1> {
    let encoded = serde_json::to_vec(value)
        .map_err(|error| MeubMomentRegionErrorV1::Serialization(error.to_string()))?;
    let mut hasher = Sha256::new();
    hasher.update(domain.as_bytes());
    hasher.update([0_u8]);
    hasher.update(encoded);
    Ok(format!("{:x}", hasher.finalize()))
}

fn evidence_qualified_v1(
    evidence: &Option<MeubEvidenceReferenceV1>,
    field: &str,
    reasons: &mut Vec<String>,
) -> bool {
    let Some(reference) = evidence else {
        reasons.push(format!("{field}_EVIDENCE_MISSING"));
        return false;
    };
    if reference.evidence_ref.trim().is_empty() {
        reasons.push(format!("{field}_REFERENCE_MISSING"));
        return false;
    }
    if !valid_sha256_v1(&reference.evidence_sha256) {
        reasons.push(format!("{field}_DIGEST_INVALID"));
        return false;
    }
    if reference.qualification != MeubEvidenceQualificationV1::Qualified {
        reasons.push(format!("{field}_NOT_CURRENTLY_QUALIFIED"));
        return false;
    }
    true
}

fn validate_and_canonicalize_v1(
    input: &MeubMomentRegionInputV1,
) -> Result<CanonicalSupportV1, MeubMomentRegionErrorV1> {
    if input.schema != MEUB_MOMENT_REGION_INPUT_SCHEMA_V1 {
        return Err(MeubMomentRegionErrorV1::InvalidInput(
            "unsupported moment-region schema".into(),
        ));
    }
    for (value, field) in [
        (&input.measurand_id, "measurand_id"),
        (&input.unit, "unit"),
        (&input.squared_unit, "squared_unit"),
        (&input.objective_id, "objective_id"),
        (&input.coverage_method_id, "coverage_method_id"),
        (&input.population_frame_id, "population_frame_id"),
    ] {
        if value.trim().is_empty() {
            return Err(MeubMomentRegionErrorV1::InvalidInput(format!(
                "{field} must not be empty"
            )));
        }
    }
    if input.squared_unit != format!("{}^2", input.unit) {
        return Err(MeubMomentRegionErrorV1::InvalidInput(
            "squared_unit must equal unit followed by ^2 in v0.1".into(),
        ));
    }
    if !(MEUB_MOMENT_REGION_MIN_SUPPORT_V1..=MEUB_MOMENT_REGION_MAX_SUPPORT_V1)
        .contains(&input.support.len())
    {
        return Err(MeubMomentRegionErrorV1::InvalidInput(format!(
            "support size must be in {}..={}",
            MEUB_MOMENT_REGION_MIN_SUPPORT_V1, MEUB_MOMENT_REGION_MAX_SUPPORT_V1
        )));
    }
    if input.mean_lower.checked_cmp(input.mean_upper)? == Ordering::Greater {
        return Err(MeubMomentRegionErrorV1::InvalidInput(
            "mean lower bound exceeds mean upper bound".into(),
        ));
    }
    if input
        .raw_second_moment_lower
        .checked_cmp(input.raw_second_moment_upper)?
        == Ordering::Greater
    {
        return Err(MeubMomentRegionErrorV1::InvalidInput(
            "raw second moment lower bound exceeds upper bound".into(),
        ));
    }
    if !input.raw_second_moment_lower.is_non_negative() {
        return Err(MeubMomentRegionErrorV1::InvalidInput(
            "raw second moment lower bound must be non-negative".into(),
        ));
    }
    if !input.coverage_level.is_non_negative()
        || input.coverage_level.is_zero()
        || input.coverage_level.checked_cmp(one_v1())? == Ordering::Greater
    {
        return Err(MeubMomentRegionErrorV1::InvalidInput(
            "coverage level must be in (0,1]".into(),
        ));
    }
    if !valid_sha256_v1(&input.population_frame_sha256)
        || !valid_sha256_v1(&input.sampling_design_sha256)
    {
        return Err(MeubMomentRegionErrorV1::InvalidInput(
            "population-frame and sampling-design digests must be 64 hex characters".into(),
        ));
    }

    let mut points = input.support.clone();
    for point in &points {
        if point.objective_value.checked_cmp(zero_v1())? == Ordering::Less
            || point.objective_value.checked_cmp(one_v1())? == Ordering::Greater
        {
            return Err(MeubMomentRegionErrorV1::InvalidInput(
                "objective values must lie in [0,1]".into(),
            ));
        }
    }
    for index in 1..points.len() {
        let mut cursor = index;
        while cursor > 0 {
            match points[cursor - 1].value.checked_cmp(points[cursor].value)? {
                Ordering::Less => break,
                Ordering::Equal => {
                    return Err(MeubMomentRegionErrorV1::InvalidInput(
                        "support values must be distinct".into(),
                    ));
                }
                Ordering::Greater => points.swap(cursor - 1, cursor),
            }
            cursor -= 1;
        }
    }
    Ok(CanonicalSupportV1 { points })
}

#[allow(clippy::too_many_arguments)]
struct MeubMomentRegionReportFieldsV1 {
    status: MeubMomentRegionStatusV1,
    canonical_support: Vec<RationalV1>,
    lower_bound: Option<RationalV1>,
    upper_bound: Option<RationalV1>,
    lower_witness: Option<MeubMomentWitnessV1>,
    upper_witness: Option<MeubMomentWitnessV1>,
    lower_dual_certificate: Option<MeubMomentRegionDualCertificateV1>,
    upper_dual_certificate: Option<MeubMomentRegionDualCertificateV1>,
    feasible_vertex_count: usize,
    reasons: Vec<String>,
}

fn make_report_v1(
    input: &MeubMomentRegionInputV1,
    fields: MeubMomentRegionReportFieldsV1,
) -> Result<MeubMomentRegionReportV1, MeubMomentRegionErrorV1> {
    let MeubMomentRegionReportFieldsV1 {
        status,
        canonical_support,
        lower_bound,
        upper_bound,
        lower_witness,
        upper_witness,
        lower_dual_certificate,
        upper_dual_certificate,
        feasible_vertex_count,
        reasons,
    } = fields;
    let input_sha256 = digest_serializable_v1("symthaea.semi.meub-moment-region-input.v1", input)?;
    let mut report = MeubMomentRegionReportV1 {
        schema: MEUB_MOMENT_REGION_REPORT_SCHEMA_V1.into(),
        status,
        measurand_id: input.measurand_id.clone(),
        unit: input.unit.clone(),
        objective_id: input.objective_id.clone(),
        canonical_support,
        mean_lower: input.mean_lower,
        mean_upper: input.mean_upper,
        raw_second_moment_lower: input.raw_second_moment_lower,
        raw_second_moment_upper: input.raw_second_moment_upper,
        lower_bound,
        upper_bound,
        lower_witness,
        upper_witness,
        lower_dual_certificate,
        upper_dual_certificate,
        feasible_vertex_count,
        reasons,
        input_sha256,
        report_sha256: String::new(),
    };
    report.report_sha256.clear();
    report.report_sha256 =
        digest_serializable_v1("symthaea.semi.meub-moment-region-report.v1", &report)?;
    Ok(report)
}

fn solve_square_system_v1(
    mut matrix: Vec<Vec<RationalV1>>,
    mut rhs: Vec<RationalV1>,
) -> Result<Option<Vec<RationalV1>>, MeubMomentRegionErrorV1> {
    let n = matrix.len();
    if rhs.len() != n || matrix.iter().any(|row| row.len() != n) {
        return Err(MeubMomentRegionErrorV1::InvalidInput(
            "linear system must be square".into(),
        ));
    }
    for column in 0..n {
        let Some(pivot) = (column..n).find(|row| !matrix[*row][column].is_zero()) else {
            return Ok(None);
        };
        matrix.swap(column, pivot);
        rhs.swap(column, pivot);
        let pivot_value = matrix[column][column];
        for index in column..n {
            matrix[column][index] = matrix[column][index].checked_div(pivot_value)?;
        }
        rhs[column] = rhs[column].checked_div(pivot_value)?;

        for row in 0..n {
            if row == column {
                continue;
            }
            let factor = matrix[row][column];
            if factor.is_zero() {
                continue;
            }
            for index in column..n {
                matrix[row][index] =
                    matrix[row][index].checked_sub(factor.checked_mul(matrix[column][index])?)?;
            }
            rhs[row] = rhs[row].checked_sub(factor.checked_mul(rhs[column])?)?;
        }
    }
    Ok(Some(rhs))
}

fn candidate_moments_v1(
    support: &[MeubMomentSupportPointV1],
    masses: &[RationalV1],
) -> Result<(RationalV1, RationalV1, RationalV1), MeubMomentRegionErrorV1> {
    let mut total_mass = zero_v1();
    let mut mean = zero_v1();
    let mut raw_second = zero_v1();
    let mut objective = zero_v1();
    for (point, mass) in support.iter().zip(masses.iter()) {
        total_mass = total_mass.checked_add(*mass)?;
        mean = mean.checked_add(mass.checked_mul(point.value)?)?;
        raw_second =
            raw_second.checked_add(mass.checked_mul(point.value.checked_mul(point.value)?)?)?;
        objective = objective.checked_add(mass.checked_mul(point.objective_value)?)?;
    }
    if total_mass != one_v1() {
        return Err(MeubMomentRegionErrorV1::CertificateFailure);
    }
    Ok((mean, raw_second, objective))
}

fn candidate_is_feasible_v1(
    input: &MeubMomentRegionInputV1,
    support: &[MeubMomentSupportPointV1],
    masses: &[RationalV1],
) -> Result<Option<PrimalVertexV1>, MeubMomentRegionErrorV1> {
    if masses.len() != support.len() {
        return Ok(None);
    }
    for mass in masses {
        if mass.checked_cmp(zero_v1())? == Ordering::Less {
            return Ok(None);
        }
    }
    let (mean, raw_second_moment, objective) = candidate_moments_v1(support, masses)?;
    if mean.checked_cmp(input.mean_lower)? == Ordering::Less
        || mean.checked_cmp(input.mean_upper)? == Ordering::Greater
        || raw_second_moment.checked_cmp(input.raw_second_moment_lower)? == Ordering::Less
        || raw_second_moment.checked_cmp(input.raw_second_moment_upper)? == Ordering::Greater
    {
        return Ok(None);
    }
    Ok(Some(PrimalVertexV1 {
        masses: masses.to_vec(),
        objective,
        mean,
        raw_second_moment,
    }))
}

fn push_unique_vertex_v1(vertices: &mut Vec<PrimalVertexV1>, candidate: Option<PrimalVertexV1>) {
    let Some(candidate) = candidate else {
        return;
    };
    if !vertices
        .iter()
        .any(|existing| existing.masses == candidate.masses)
    {
        vertices.push(candidate);
    }
}

fn enumerate_primal_vertices_v1(
    input: &MeubMomentRegionInputV1,
    support: &[MeubMomentSupportPointV1],
) -> Result<Vec<PrimalVertexV1>, MeubMomentRegionErrorV1> {
    let n = support.len();
    let mut vertices = Vec::new();

    // One-point vertices: normalization alone fixes the mass.
    for first in 0..n {
        let mut masses = vec![zero_v1(); n];
        masses[first] = one_v1();
        let candidate = candidate_is_feasible_v1(input, support, &masses)?;
        push_unique_vertex_v1(&mut vertices, candidate);
    }

    // Two-point vertices: normalization plus one active moment boundary.
    for first in 0..n {
        for second in (first + 1)..n {
            let x = [support[first].value, support[second].value];
            for (row, bound) in [
                ([x[0], x[1]], input.mean_lower),
                ([x[0], x[1]], input.mean_upper),
                (
                    [x[0].checked_mul(x[0])?, x[1].checked_mul(x[1])?],
                    input.raw_second_moment_lower,
                ),
                (
                    [x[0].checked_mul(x[0])?, x[1].checked_mul(x[1])?],
                    input.raw_second_moment_upper,
                ),
            ] {
                let matrix = vec![vec![one_v1(), one_v1()], vec![row[0], row[1]]];
                let Some(solution) = solve_square_system_v1(matrix, vec![one_v1(), bound])? else {
                    continue;
                };
                let mut masses = vec![zero_v1(); n];
                masses[first] = solution[0];
                masses[second] = solution[1];
                let candidate = candidate_is_feasible_v1(input, support, &masses)?;
                push_unique_vertex_v1(&mut vertices, candidate);
            }
        }
    }

    // Three-point vertices: normalization plus one active mean and one
    // active raw-second-moment boundary (four possible corners).
    for first in 0..n {
        for second in (first + 1)..n {
            for third in (second + 1)..n {
                let indices = [first, second, third];
                let x = [
                    support[first].value,
                    support[second].value,
                    support[third].value,
                ];
                let squared = [
                    x[0].checked_mul(x[0])?,
                    x[1].checked_mul(x[1])?,
                    x[2].checked_mul(x[2])?,
                ];
                for mean_bound in [input.mean_lower, input.mean_upper] {
                    for second_bound in
                        [input.raw_second_moment_lower, input.raw_second_moment_upper]
                    {
                        let matrix = vec![
                            vec![one_v1(), one_v1(), one_v1()],
                            vec![x[0], x[1], x[2]],
                            vec![squared[0], squared[1], squared[2]],
                        ];
                        let Some(solution) = solve_square_system_v1(
                            matrix,
                            vec![one_v1(), mean_bound, second_bound],
                        )?
                        else {
                            continue;
                        };
                        let mut masses = vec![zero_v1(); n];
                        for (position, index) in indices.iter().enumerate() {
                            masses[*index] = solution[position];
                        }
                        let candidate = candidate_is_feasible_v1(input, support, &masses)?;
                        push_unique_vertex_v1(&mut vertices, candidate);
                    }
                }
            }
        }
    }

    Ok(vertices)
}

fn solve_dual_vertex_v1(
    constraints: &[LinearConstraintV1],
    indices: [usize; 3],
) -> Result<Option<[RationalV1; 3]>, MeubMomentRegionErrorV1> {
    let matrix = indices
        .iter()
        .map(|index| constraints[*index].coefficients.to_vec())
        .collect();
    let rhs = indices
        .iter()
        .map(|index| constraints[*index].upper_bound)
        .collect();
    let Some(solution) = solve_square_system_v1(matrix, rhs)? else {
        return Ok(None);
    };
    Ok(Some([solution[0], solution[1], solution[2]]))
}

fn dual_feasible_v1(
    support: &[MeubMomentSupportPointV1],
    coefficients: [RationalV1; 3],
    is_lower: bool,
    b_sign: i8,
    c_sign: i8,
) -> Result<bool, MeubMomentRegionErrorV1> {
    let zero = zero_v1();
    let b_comparison = coefficients[1].checked_cmp(zero)?;
    let c_comparison = coefficients[2].checked_cmp(zero)?;
    if (b_sign > 0 && b_comparison == Ordering::Less)
        || (b_sign < 0 && b_comparison == Ordering::Greater)
        || (c_sign > 0 && c_comparison == Ordering::Less)
        || (c_sign < 0 && c_comparison == Ordering::Greater)
    {
        return Ok(false);
    }
    for point in support {
        let mut value = coefficients[0].checked_add(coefficients[1].checked_mul(point.value)?)?;
        value = value
            .checked_add(coefficients[2].checked_mul(point.value.checked_mul(point.value)?)?)?;
        if (is_lower && value.checked_cmp(point.objective_value)? == Ordering::Greater)
            || (!is_lower && value.checked_cmp(point.objective_value)? == Ordering::Less)
        {
            return Ok(false);
        }
    }
    Ok(true)
}

fn dual_support_function_v1(
    input: &MeubMomentRegionInputV1,
    coefficients: [RationalV1; 3],
    is_lower: bool,
) -> Result<(RationalV1, RationalV1, RationalV1), MeubMomentRegionErrorV1> {
    let zero = zero_v1();
    let b_non_negative = coefficients[1].checked_cmp(zero)? != Ordering::Less;
    let c_non_negative = coefficients[2].checked_cmp(zero)? != Ordering::Less;
    let selected_mean = if is_lower {
        if b_non_negative {
            input.mean_lower
        } else {
            input.mean_upper
        }
    } else if b_non_negative {
        input.mean_upper
    } else {
        input.mean_lower
    };
    let selected_second = if is_lower {
        if c_non_negative {
            input.raw_second_moment_lower
        } else {
            input.raw_second_moment_upper
        }
    } else if c_non_negative {
        input.raw_second_moment_upper
    } else {
        input.raw_second_moment_lower
    };
    let mut objective = coefficients[0].checked_add(coefficients[1].checked_mul(selected_mean)?)?;
    objective = objective.checked_add(coefficients[2].checked_mul(selected_second)?)?;
    Ok((selected_mean, selected_second, objective))
}

fn dual_certificate_for_coefficients_v1(
    input: &MeubMomentRegionInputV1,
    support: &[MeubMomentSupportPointV1],
    coefficients: [RationalV1; 3],
    is_lower: bool,
) -> Result<MeubMomentRegionDualCertificateV1, MeubMomentRegionErrorV1> {
    let mut slacks = Vec::with_capacity(support.len());
    for point in support {
        let mut polynomial =
            coefficients[0].checked_add(coefficients[1].checked_mul(point.value)?)?;
        polynomial = polynomial
            .checked_add(coefficients[2].checked_mul(point.value.checked_mul(point.value)?)?)?;
        slacks.push(if is_lower {
            point.objective_value.checked_sub(polynomial)?
        } else {
            polynomial.checked_sub(point.objective_value)?
        });
    }
    let (selected_mean, selected_raw_second_moment, dual_objective) =
        dual_support_function_v1(input, coefficients, is_lower)?;
    Ok(MeubMomentRegionDualCertificateV1 {
        polynomial_coefficients: coefficients,
        per_support_slacks: slacks,
        selected_mean,
        selected_raw_second_moment,
        dual_objective,
    })
}

fn enumerate_dual_certificate_v1(
    input: &MeubMomentRegionInputV1,
    support: &[MeubMomentSupportPointV1],
    is_lower: bool,
) -> Result<Option<MeubMomentRegionDualCertificateV1>, MeubMomentRegionErrorV1> {
    let mut constraints = Vec::with_capacity(support.len() + 2);
    for point in support {
        let x = point.value;
        let x_squared = x.checked_mul(x)?;
        if is_lower {
            constraints.push(LinearConstraintV1 {
                coefficients: [one_v1(), x, x_squared],
                upper_bound: point.objective_value,
            });
        } else {
            constraints.push(LinearConstraintV1 {
                coefficients: [
                    one_v1().checked_neg()?,
                    x.checked_neg()?,
                    x_squared.checked_neg()?,
                ],
                upper_bound: point.objective_value.checked_neg()?,
            });
        }
    }

    let zero = zero_v1();
    let mut best: Option<MeubMomentRegionDualCertificateV1> = None;

    // Split the piecewise-linear support function into its four coefficient
    // sign quadrants. Each feasible dual polyhedron is pointed and has a
    // three-constraint vertex because the support contains >=3 distinct x.
    for b_sign in [1_i8, -1_i8] {
        for c_sign in [1_i8, -1_i8] {
            let mut quadrant = constraints.clone();
            quadrant.push(LinearConstraintV1 {
                coefficients: [zero, RationalV1::from_integer(-(b_sign as i128)), zero],
                upper_bound: zero,
            });
            quadrant.push(LinearConstraintV1 {
                coefficients: [zero, zero, RationalV1::from_integer(-(c_sign as i128))],
                upper_bound: zero,
            });

            for first in 0..quadrant.len() {
                for second in (first + 1)..quadrant.len() {
                    for third in (second + 1)..quadrant.len() {
                        let Some(coefficients) =
                            solve_dual_vertex_v1(&quadrant, [first, second, third])?
                        else {
                            continue;
                        };
                        if !dual_feasible_v1(support, coefficients, is_lower, b_sign, c_sign)? {
                            continue;
                        }
                        let candidate = dual_certificate_for_coefficients_v1(
                            input,
                            support,
                            coefficients,
                            is_lower,
                        )?;
                        match &best {
                            None => best = Some(candidate),
                            Some(current) => {
                                let ordering = candidate
                                    .dual_objective
                                    .checked_cmp(current.dual_objective)?;
                                let improves = if is_lower {
                                    ordering == Ordering::Greater
                                } else {
                                    ordering == Ordering::Less
                                };
                                if improves {
                                    best = Some(candidate);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(best)
}

fn verify_primal_witness_v1(
    input: &MeubMomentRegionInputV1,
    support: &[MeubMomentSupportPointV1],
    witness: &MeubMomentWitnessV1,
    expected_objective: RationalV1,
) -> Result<bool, MeubMomentRegionErrorV1> {
    if witness.masses.len() != support.len() {
        return Ok(false);
    }
    for mass in &witness.masses {
        if mass.checked_cmp(zero_v1())? == Ordering::Less {
            return Ok(false);
        }
    }
    let (mean, second, objective) = candidate_moments_v1(support, &witness.masses)?;
    Ok(mean == witness.mean
        && second == witness.raw_second_moment
        && objective == witness.objective_value
        && objective == expected_objective
        && mean.checked_cmp(input.mean_lower)? != Ordering::Less
        && mean.checked_cmp(input.mean_upper)? != Ordering::Greater
        && second.checked_cmp(input.raw_second_moment_lower)? != Ordering::Less
        && second.checked_cmp(input.raw_second_moment_upper)? != Ordering::Greater)
}

fn verify_dual_certificate_v1(
    input: &MeubMomentRegionInputV1,
    support: &[MeubMomentSupportPointV1],
    certificate: &MeubMomentRegionDualCertificateV1,
    expected_bound: RationalV1,
    is_lower: bool,
) -> Result<bool, MeubMomentRegionErrorV1> {
    if certificate.per_support_slacks.len() != support.len() {
        return Ok(false);
    }
    let (selected_mean, selected_second, dual_objective) =
        dual_support_function_v1(input, certificate.polynomial_coefficients, is_lower)?;
    if selected_mean != certificate.selected_mean
        || selected_second != certificate.selected_raw_second_moment
        || dual_objective != certificate.dual_objective
        || dual_objective != expected_bound
    {
        return Ok(false);
    }
    for (point, supplied_slack) in support.iter().zip(certificate.per_support_slacks.iter()) {
        let mut polynomial = certificate.polynomial_coefficients[0]
            .checked_add(certificate.polynomial_coefficients[1].checked_mul(point.value)?)?;
        polynomial = polynomial.checked_add(
            certificate.polynomial_coefficients[2]
                .checked_mul(point.value.checked_mul(point.value)?)?,
        )?;
        let expected_slack = if is_lower {
            point.objective_value.checked_sub(polynomial)?
        } else {
            polynomial.checked_sub(point.objective_value)?
        };
        if expected_slack.checked_cmp(zero_v1())? == Ordering::Less
            || expected_slack != *supplied_slack
        {
            return Ok(false);
        }
    }
    Ok(true)
}

fn verify_report_digest_v1(
    report: &MeubMomentRegionReportV1,
) -> Result<bool, MeubMomentRegionErrorV1> {
    let mut candidate = report.clone();
    let supplied = candidate.report_sha256.clone();
    candidate.report_sha256.clear();
    let expected =
        digest_serializable_v1("symthaea.semi.meub-moment-region-report.v1", &candidate)?;
    Ok(valid_sha256_v1(&supplied) && supplied == expected)
}

/// Exact mathematical solver. It does not assert the physical validity or
/// simultaneous coverage of the supplied support and moment rectangle.
pub fn solve_meub_moment_region_v1(
    input: &MeubMomentRegionInputV1,
) -> Result<MeubMomentRegionReportV1, MeubMomentRegionErrorV1> {
    let canonical = validate_and_canonicalize_v1(input)?;
    let support = &canonical.points;
    let support_values: Vec<RationalV1> = support.iter().map(|point| point.value).collect();

    for outcome in &input.observed_outcomes {
        if !support.iter().any(|point| point.value == *outcome) {
            return make_report_v1(
                input,
                MeubMomentRegionReportFieldsV1 {
                    status: MeubMomentRegionStatusV1::OutOfEnvelope,
                    canonical_support: support_values,
                    lower_bound: None,
                    upper_bound: None,
                    lower_witness: None,
                    upper_witness: None,
                    lower_dual_certificate: None,
                    upper_dual_certificate: None,
                    feasible_vertex_count: 0,
                    reasons: vec!["OBSERVED_OUTCOME_OUTSIDE_DECLARED_FINITE_SUPPORT".into()],
                },
            );
        }
    }

    let vertices = enumerate_primal_vertices_v1(input, support)?;
    if vertices.is_empty() {
        return make_report_v1(
            input,
            MeubMomentRegionReportFieldsV1 {
                status: MeubMomentRegionStatusV1::InfeasibleInput,
                canonical_support: support_values,
                lower_bound: None,
                upper_bound: None,
                lower_witness: None,
                upper_witness: None,
                lower_dual_certificate: None,
                upper_dual_certificate: None,
                feasible_vertex_count: 0,
                reasons: vec!["NO_FEASIBLE_FINITE_SUPPORT_DISTRIBUTION_EXISTS".into()],
            },
        );
    }

    let mut lower_vertex = vertices[0].clone();
    let mut upper_vertex = vertices[0].clone();
    for vertex in vertices.iter().skip(1) {
        if vertex.objective.checked_cmp(lower_vertex.objective)? == Ordering::Less {
            lower_vertex = vertex.clone();
        }
        if vertex.objective.checked_cmp(upper_vertex.objective)? == Ordering::Greater {
            upper_vertex = vertex.clone();
        }
    }

    let lower_dual = enumerate_dual_certificate_v1(input, support, true)?
        .ok_or(MeubMomentRegionErrorV1::CertificateFailure)?;
    let upper_dual = enumerate_dual_certificate_v1(input, support, false)?
        .ok_or(MeubMomentRegionErrorV1::CertificateFailure)?;

    if lower_dual.dual_objective != lower_vertex.objective
        || upper_dual.dual_objective != upper_vertex.objective
    {
        return Err(MeubMomentRegionErrorV1::CertificateFailure);
    }

    let lower_witness = MeubMomentWitnessV1 {
        masses: lower_vertex.masses,
        mean: lower_vertex.mean,
        raw_second_moment: lower_vertex.raw_second_moment,
        objective_value: lower_vertex.objective,
    };
    let upper_witness = MeubMomentWitnessV1 {
        masses: upper_vertex.masses,
        mean: upper_vertex.mean,
        raw_second_moment: upper_vertex.raw_second_moment,
        objective_value: upper_vertex.objective,
    };

    let report = make_report_v1(
        input,
        MeubMomentRegionReportFieldsV1 {
            status: MeubMomentRegionStatusV1::FeasibleExact,
            canonical_support: support_values,
            lower_bound: Some(lower_vertex.objective),
            upper_bound: Some(upper_vertex.objective),
            lower_witness: Some(lower_witness),
            upper_witness: Some(upper_witness),
            lower_dual_certificate: Some(lower_dual),
            upper_dual_certificate: Some(upper_dual),
            feasible_vertex_count: vertices.len(),
            reasons: Vec::new(),
        },
    )?;

    if !verify_optimality_certificates_v1(input, &report)? {
        return Err(MeubMomentRegionErrorV1::CertificateFailure);
    }
    Ok(report)
}

/// Evidence-gated evaluator. Region coverage is consumed as an upstream
/// qualification claim and is not proven or authenticated by this solver.
pub fn evaluate_meub_moment_region_v1(
    input: &MeubMomentRegionInputV1,
) -> Result<MeubMomentRegionReportV1, MeubMomentRegionErrorV1> {
    let canonical = validate_and_canonicalize_v1(input)?;
    let support: Vec<RationalV1> = canonical.points.iter().map(|point| point.value).collect();
    let mut reasons = Vec::new();

    let support_ok = evidence_qualified_v1(&input.support_evidence, "SUPPORT", &mut reasons);
    let region_ok =
        evidence_qualified_v1(&input.moment_region_evidence, "MOMENT_REGION", &mut reasons);

    if !input.joint_coverage_attested {
        reasons.push("JOINT_COVERAGE_UNATTESTED".into());
    }
    if !input.source_inventory_complete {
        reasons.push("SOURCE_INVENTORY_INCOMPLETE".into());
    }
    if !valid_sha256_v1(&input.population_frame_sha256) {
        reasons.push("POPULATION_FRAME_DIGEST_INVALID".into());
    }
    if !valid_sha256_v1(&input.sampling_design_sha256) {
        reasons.push("SAMPLING_DESIGN_DIGEST_INVALID".into());
    }

    if !support_ok
        || !region_ok
        || !input.joint_coverage_attested
        || !input.source_inventory_complete
        || !valid_sha256_v1(&input.population_frame_sha256)
        || !valid_sha256_v1(&input.sampling_design_sha256)
    {
        return make_report_v1(
            input,
            MeubMomentRegionReportFieldsV1 {
                status: MeubMomentRegionStatusV1::Indeterminate,
                canonical_support: support,
                lower_bound: None,
                upper_bound: None,
                lower_witness: None,
                upper_witness: None,
                lower_dual_certificate: None,
                upper_dual_certificate: None,
                feasible_vertex_count: 0,
                reasons,
            },
        );
    }
    solve_meub_moment_region_v1(input)
}

pub fn verify_optimality_certificates_v1(
    input: &MeubMomentRegionInputV1,
    report: &MeubMomentRegionReportV1,
) -> Result<bool, MeubMomentRegionErrorV1> {
    if report.status != MeubMomentRegionStatusV1::FeasibleExact {
        return Ok(false);
    }
    let canonical = validate_and_canonicalize_v1(input)?;
    let support = &canonical.points;
    let (
        Some(lower),
        Some(upper),
        Some(lower_witness),
        Some(upper_witness),
        Some(lower_dual),
        Some(upper_dual),
    ) = (
        report.lower_bound,
        report.upper_bound,
        report.lower_witness.as_ref(),
        report.upper_witness.as_ref(),
        report.lower_dual_certificate.as_ref(),
        report.upper_dual_certificate.as_ref(),
    )
    else {
        return Ok(false);
    };
    if report.canonical_support != support.iter().map(|point| point.value).collect::<Vec<_>>() {
        return Ok(false);
    }
    if !verify_primal_witness_v1(input, support, lower_witness, lower)?
        || !verify_primal_witness_v1(input, support, upper_witness, upper)?
        || !verify_dual_certificate_v1(input, support, lower_dual, lower, true)?
        || !verify_dual_certificate_v1(input, support, upper_dual, upper, false)?
    {
        return Ok(false);
    }
    let input_digest = digest_serializable_v1("symthaea.semi.meub-moment-region-input.v1", input)?;
    Ok(report.input_sha256 == input_digest && verify_report_digest_v1(report)?)
}

pub fn verify_meub_moment_region_report_v1(
    input: &MeubMomentRegionInputV1,
    report: &MeubMomentRegionReportV1,
) -> Result<bool, MeubMomentRegionErrorV1> {
    let expected = evaluate_meub_moment_region_v1(input)?;
    if &expected != report {
        return Ok(false);
    }
    if report.status == MeubMomentRegionStatusV1::FeasibleExact {
        verify_optimality_certificates_v1(input, report)
    } else {
        verify_report_digest_v1(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(numerator: i128, denominator: i128) -> RationalV1 {
        RationalV1::new(numerator, denominator).unwrap()
    }

    fn support() -> Vec<MeubMomentSupportPointV1> {
        [-2_i128, -1, 0, 1, 2]
            .into_iter()
            .zip([1_i128, 0, 0, 0, 1])
            .map(|(x, loss)| MeubMomentSupportPointV1 {
                value: RationalV1::from_integer(x),
                objective_value: RationalV1::from_integer(loss),
            })
            .collect()
    }

    fn fixture_input() -> MeubMomentRegionInputV1 {
        MeubMomentRegionInputV1 {
            schema: MEUB_MOMENT_REGION_INPUT_SCHEMA_V1.into(),
            measurand_id: "synthetic_scalar_X".into(),
            unit: "nm".into(),
            squared_unit: "nm^2".into(),
            objective_id: "ABS_SPEC_LIMIT_2NM".into(),
            support: support(),
            mean_lower: q(-1, 10),
            mean_upper: q(1, 10),
            raw_second_moment_lower: q(9, 10),
            raw_second_moment_upper: q(11, 10),
            support_evidence: None,
            moment_region_evidence: None,
            joint_coverage_attested: false,
            coverage_level: q(19, 20),
            coverage_method_id: "fixture-joint-rectangle".into(),
            population_frame_id: "fixture-population".into(),
            population_frame_sha256: "a".repeat(64),
            sampling_design_sha256: "b".repeat(64),
            source_inventory_complete: false,
            observed_outcomes: Vec::new(),
        }
    }

    fn evidence(name: &str) -> MeubEvidenceReferenceV1 {
        MeubEvidenceReferenceV1 {
            evidence_ref: format!("fixture://moment-region/{name}"),
            evidence_sha256: "c".repeat(64),
            qualification: MeubEvidenceQualificationV1::Qualified,
        }
    }

    fn qualified_input() -> MeubMomentRegionInputV1 {
        let mut input = fixture_input();
        input.support_evidence = Some(evidence("support"));
        input.moment_region_evidence = Some(evidence("joint-region"));
        input.joint_coverage_attested = true;
        input.source_inventory_complete = true;
        input
    }

    #[test]
    fn joint_region_known_answer_has_exact_zero_to_eleven_fortieth_bounds() {
        let report = solve_meub_moment_region_v1(&fixture_input()).unwrap();
        assert_eq!(report.status, MeubMomentRegionStatusV1::FeasibleExact);
        assert_eq!(report.lower_bound, Some(q(0, 1)));
        assert_eq!(report.upper_bound, Some(q(11, 40)));
        assert_eq!(report.feasible_vertex_count, 20);

        let lower = report.lower_witness.as_ref().unwrap();
        assert_eq!(
            lower.masses,
            vec![q(0, 1), q(11, 20), q(0, 1), q(9, 20), q(0, 1)]
        );
        assert_eq!(lower.mean, q(-1, 10));
        assert_eq!(lower.raw_second_moment, q(1, 1));
        assert_eq!(lower.objective_value, q(0, 1));

        let upper = report.upper_witness.as_ref().unwrap();
        assert_eq!(
            upper.masses,
            vec![q(13, 80), q(0, 1), q(29, 40), q(0, 1), q(9, 80)]
        );
        assert_eq!(upper.mean, q(-1, 10));
        assert_eq!(upper.raw_second_moment, q(11, 10));
        assert_eq!(upper.objective_value, q(11, 40));

        let lower_dual = report.lower_dual_certificate.as_ref().unwrap();
        assert_eq!(
            lower_dual.polynomial_coefficients,
            [q(0, 1), q(0, 1), q(0, 1)]
        );
        assert_eq!(
            lower_dual.per_support_slacks,
            vec![q(1, 1), q(0, 1), q(0, 1), q(0, 1), q(1, 1)]
        );
        assert_eq!(lower_dual.dual_objective, q(0, 1));

        let upper_dual = report.upper_dual_certificate.as_ref().unwrap();
        assert_eq!(
            upper_dual.polynomial_coefficients,
            [q(0, 1), q(0, 1), q(1, 4)]
        );
        assert_eq!(
            upper_dual.per_support_slacks,
            vec![q(0, 1), q(1, 4), q(0, 1), q(1, 4), q(0, 1)]
        );
        assert_eq!(upper_dual.selected_mean, q(1, 10));
        assert_eq!(upper_dual.selected_raw_second_moment, q(11, 10));
        assert_eq!(upper_dual.dual_objective, q(11, 40));
        assert!(verify_optimality_certificates_v1(&fixture_input(), &report).unwrap());
    }

    #[test]
    fn exact_point_region_reproduces_meub_dist_ambiguity_fixture() {
        let mut input = fixture_input();
        input.mean_lower = q(0, 1);
        input.mean_upper = q(0, 1);
        input.raw_second_moment_lower = q(1, 1);
        input.raw_second_moment_upper = q(1, 1);
        let report = solve_meub_moment_region_v1(&input).unwrap();
        assert_eq!(report.lower_bound, Some(q(0, 1)));
        assert_eq!(report.upper_bound, Some(q(1, 4)));
    }

    #[test]
    fn missing_joint_coverage_evidence_is_indeterminate() {
        let report = evaluate_meub_moment_region_v1(&fixture_input()).unwrap();
        assert_eq!(report.status, MeubMomentRegionStatusV1::Indeterminate);
        assert_eq!(report.lower_bound, None);
        assert_eq!(report.upper_bound, None);
        assert!(report.reasons.contains(&"SUPPORT_EVIDENCE_MISSING".into()));
        assert!(
            report
                .reasons
                .contains(&"MOMENT_REGION_EVIDENCE_MISSING".into())
        );
        assert!(report.reasons.contains(&"JOINT_COVERAGE_UNATTESTED".into()));
    }

    #[test]
    fn qualified_joint_region_is_admitted_and_replayable() {
        let input = qualified_input();
        let report = evaluate_meub_moment_region_v1(&input).unwrap();
        assert_eq!(report.status, MeubMomentRegionStatusV1::FeasibleExact);
        assert_eq!(report.lower_bound, Some(q(0, 1)));
        assert_eq!(report.upper_bound, Some(q(11, 40)));
        assert!(verify_meub_moment_region_report_v1(&input, &report).unwrap());
    }

    #[test]
    fn widening_joint_moment_region_cannot_narrow_the_risk_interval() {
        let mut narrow = fixture_input();
        narrow.mean_lower = q(-1, 20);
        narrow.mean_upper = q(1, 20);
        narrow.raw_second_moment_lower = q(19, 20);
        narrow.raw_second_moment_upper = q(21, 20);
        let narrow_report = solve_meub_moment_region_v1(&narrow).unwrap();
        let wide_report = solve_meub_moment_region_v1(&fixture_input()).unwrap();
        assert!(
            wide_report
                .lower_bound
                .unwrap()
                .checked_cmp(narrow_report.lower_bound.unwrap())
                .unwrap()
                != Ordering::Greater
        );
        assert!(
            wide_report
                .upper_bound
                .unwrap()
                .checked_cmp(narrow_report.upper_bound.unwrap())
                .unwrap()
                != Ordering::Less
        );
    }

    #[test]
    fn infeasible_moment_region_is_not_repaired() {
        let mut input = fixture_input();
        input.raw_second_moment_lower = q(5, 1);
        input.raw_second_moment_upper = q(6, 1);
        let report = solve_meub_moment_region_v1(&input).unwrap();
        assert_eq!(report.status, MeubMomentRegionStatusV1::InfeasibleInput);
        assert_eq!(report.lower_bound, None);
        assert_eq!(report.upper_bound, None);
    }

    #[test]
    fn support_permutation_has_canonical_witnesses_and_bounds() {
        let original = solve_meub_moment_region_v1(&fixture_input()).unwrap();
        let mut permuted = fixture_input();
        permuted.support.reverse();
        let candidate = solve_meub_moment_region_v1(&permuted).unwrap();
        assert_eq!(candidate.canonical_support, original.canonical_support);
        assert_eq!(candidate.lower_bound, original.lower_bound);
        assert_eq!(candidate.upper_bound, original.upper_bound);
        assert_eq!(candidate.lower_witness, original.lower_witness);
        assert_eq!(candidate.upper_witness, original.upper_witness);
    }

    #[test]
    fn observed_value_outside_support_returns_out_of_envelope() {
        let mut input = fixture_input();
        input.observed_outcomes.push(q(3, 1));
        let report = solve_meub_moment_region_v1(&input).unwrap();
        assert_eq!(report.status, MeubMomentRegionStatusV1::OutOfEnvelope);
        assert_eq!(report.lower_bound, None);
        assert_eq!(report.upper_bound, None);
    }

    #[test]
    fn tampered_dual_or_report_digest_is_rejected() {
        let input = qualified_input();
        let mut report = evaluate_meub_moment_region_v1(&input).unwrap();
        assert!(verify_meub_moment_region_report_v1(&input, &report).unwrap());
        report
            .upper_dual_certificate
            .as_mut()
            .unwrap()
            .dual_objective = q(1, 3);
        assert!(!verify_optimality_certificates_v1(&input, &report).unwrap());
    }

    #[test]
    fn reversed_region_bounds_are_rejected() {
        let mut input = fixture_input();
        input.mean_lower = q(1, 1);
        input.mean_upper = q(0, 1);
        assert!(matches!(
            solve_meub_moment_region_v1(&input),
            Err(MeubMomentRegionErrorV1::InvalidInput(_))
        ));
    }

    #[test]
    fn rational_overflow_does_not_produce_a_result() {
        assert!(matches!(
            RationalV1::new(i128::MIN, -1),
            Err(
                super::super::meub_moment_ambiguity::MeubMomentAmbiguityErrorV1::ArithmeticOverflow
            )
        ));
    }
}
