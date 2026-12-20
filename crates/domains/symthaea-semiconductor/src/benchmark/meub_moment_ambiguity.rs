// Copyright (C) 2024-2026 Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
//! Exact finite-support, moment-constrained decision-risk bounds for MEUB.
//!
//! The mathematical solver is a small exact LP reference for scalar support
//! containing 3..=8 points. It enumerates all non-singular three-column bases
//! and returns extremal witness distributions. Evidence admission is separate:
//! the low-level solver is for mathematical fixtures, while the admitted API
//! fails closed when support, moment, or source-inventory evidence is missing.
//! No claim is made outside the supplied finite support.

use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use thiserror::Error;

pub const MEUB_MOMENT_AMBIGUITY_INPUT_SCHEMA_V1: &str =
    "luminous.semi-bench.meub-moment-ambiguity-input.v1";
pub const MEUB_MOMENT_AMBIGUITY_REPORT_SCHEMA_V1: &str =
    "luminous.semi-bench.meub-moment-ambiguity-report.v1";
pub const MEUB_MOMENT_AMBIGUITY_MAX_SUPPORT_V1: usize = 8;
pub const MEUB_MOMENT_AMBIGUITY_MIN_SUPPORT_V1: usize = 3;

/// A reduced exact rational with a positive, non-zero denominator.
/// JSON uses canonical numerator/denominator strings.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RationalV1 {
    numerator: i128,
    denominator: i128,
}

impl RationalV1 {
    pub fn new(numerator: i128, denominator: i128) -> Result<Self, MeubMomentAmbiguityErrorV1> {
        if denominator == 0 {
            return Err(MeubMomentAmbiguityErrorV1::InvalidInput(
                "rational denominator must be non-zero".into(),
            ));
        }
        let (numerator, denominator) = if denominator < 0 {
            (
                numerator
                    .checked_neg()
                    .ok_or(MeubMomentAmbiguityErrorV1::ArithmeticOverflow)?,
                denominator
                    .checked_neg()
                    .ok_or(MeubMomentAmbiguityErrorV1::ArithmeticOverflow)?,
            )
        } else {
            (numerator, denominator)
        };
        let divisor = gcd_u128(numerator.unsigned_abs(), denominator as u128);
        let divisor =
            i128::try_from(divisor).map_err(|_| MeubMomentAmbiguityErrorV1::ArithmeticOverflow)?;
        Ok(Self {
            numerator: numerator / divisor,
            denominator: denominator / divisor,
        })
    }

    pub fn from_integer(value: i128) -> Self {
        Self {
            numerator: value,
            denominator: 1,
        }
    }

    pub fn numerator(self) -> i128 {
        self.numerator
    }

    pub fn denominator(self) -> i128 {
        self.denominator
    }

    pub fn is_zero(self) -> bool {
        self.numerator == 0
    }

    pub fn is_non_negative(self) -> bool {
        self.numerator >= 0
    }

    pub fn checked_neg(self) -> Result<Self, MeubMomentAmbiguityErrorV1> {
        Self::new(
            self.numerator
                .checked_neg()
                .ok_or(MeubMomentAmbiguityErrorV1::ArithmeticOverflow)?,
            self.denominator,
        )
    }

    pub fn checked_add(self, other: Self) -> Result<Self, MeubMomentAmbiguityErrorV1> {
        let common = gcd_u128(self.denominator as u128, other.denominator as u128);
        let common =
            i128::try_from(common).map_err(|_| MeubMomentAmbiguityErrorV1::ArithmeticOverflow)?;
        let left_scale = other.denominator / common;
        let right_scale = self.denominator / common;
        let left = self
            .numerator
            .checked_mul(left_scale)
            .ok_or(MeubMomentAmbiguityErrorV1::ArithmeticOverflow)?;
        let right = other
            .numerator
            .checked_mul(right_scale)
            .ok_or(MeubMomentAmbiguityErrorV1::ArithmeticOverflow)?;
        let numerator = left
            .checked_add(right)
            .ok_or(MeubMomentAmbiguityErrorV1::ArithmeticOverflow)?;
        let denominator = self
            .denominator
            .checked_mul(left_scale)
            .ok_or(MeubMomentAmbiguityErrorV1::ArithmeticOverflow)?;
        Self::new(numerator, denominator)
    }

    pub fn checked_sub(self, other: Self) -> Result<Self, MeubMomentAmbiguityErrorV1> {
        self.checked_add(other.checked_neg()?)
    }

    pub fn checked_mul(self, other: Self) -> Result<Self, MeubMomentAmbiguityErrorV1> {
        let cancel_left = gcd_u128(self.numerator.unsigned_abs(), other.denominator as u128);
        let cancel_right = gcd_u128(other.numerator.unsigned_abs(), self.denominator as u128);
        let cancel_left = i128::try_from(cancel_left)
            .map_err(|_| MeubMomentAmbiguityErrorV1::ArithmeticOverflow)?;
        let cancel_right = i128::try_from(cancel_right)
            .map_err(|_| MeubMomentAmbiguityErrorV1::ArithmeticOverflow)?;
        let left_num = self.numerator / cancel_left;
        let right_num = other.numerator / cancel_right;
        let left_den = self.denominator / cancel_right;
        let right_den = other.denominator / cancel_left;
        let numerator = left_num
            .checked_mul(right_num)
            .ok_or(MeubMomentAmbiguityErrorV1::ArithmeticOverflow)?;
        let denominator = left_den
            .checked_mul(right_den)
            .ok_or(MeubMomentAmbiguityErrorV1::ArithmeticOverflow)?;
        Self::new(numerator, denominator)
    }

    pub fn checked_div(self, other: Self) -> Result<Self, MeubMomentAmbiguityErrorV1> {
        if other.numerator == 0 {
            return Err(MeubMomentAmbiguityErrorV1::InvalidInput(
                "division by zero rational".into(),
            ));
        }
        Self::new(other.denominator, other.numerator)
            .and_then(|reciprocal| self.checked_mul(reciprocal))
    }

    pub fn checked_cmp(self, other: Self) -> Result<Ordering, MeubMomentAmbiguityErrorV1> {
        let common = gcd_u128(self.denominator as u128, other.denominator as u128);
        let common =
            i128::try_from(common).map_err(|_| MeubMomentAmbiguityErrorV1::ArithmeticOverflow)?;
        let left = self
            .numerator
            .checked_mul(other.denominator / common)
            .ok_or(MeubMomentAmbiguityErrorV1::ArithmeticOverflow)?;
        let right = other
            .numerator
            .checked_mul(self.denominator / common)
            .ok_or(MeubMomentAmbiguityErrorV1::ArithmeticOverflow)?;
        Ok(left.cmp(&right))
    }

    fn squared(self) -> Result<Self, MeubMomentAmbiguityErrorV1> {
        self.checked_mul(self)
    }
}

impl Serialize for RationalV1 {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&format!("{}/{}", self.numerator, self.denominator))
    }
}

impl<'de> Deserialize<'de> for RationalV1 {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        let (numerator, denominator) = value
            .split_once('/')
            .ok_or_else(|| de::Error::custom("rational must use numerator/denominator form"))?;
        let numerator = numerator
            .parse::<i128>()
            .map_err(|_| de::Error::custom("invalid signed 128-bit rational numerator"))?;
        let denominator = denominator
            .parse::<i128>()
            .map_err(|_| de::Error::custom("invalid signed 128-bit rational denominator"))?;
        Self::new(numerator, denominator).map_err(de::Error::custom)
    }
}

fn gcd_u128(mut left: u128, mut right: u128) -> u128 {
    while right != 0 {
        let remainder = left % right;
        left = right;
        right = remainder;
    }
    left.max(1)
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MeubEvidenceQualificationV1 {
    Qualified,
    Unknown,
    Revoked,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MeubEvidenceReferenceV1 {
    pub evidence_ref: String,
    pub evidence_sha256: String,
    pub qualification: MeubEvidenceQualificationV1,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MeubMomentSupportPointV1 {
    pub value: RationalV1,
    /// A predeclared unitless decision loss/event score in [0, 1].
    pub objective_value: RationalV1,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MeubMomentAmbiguityInputV1 {
    pub schema: String,
    pub measurand_id: String,
    pub unit: String,
    pub squared_unit: String,
    pub objective_id: String,
    pub support: Vec<MeubMomentSupportPointV1>,
    pub mean: RationalV1,
    pub raw_second_moment: RationalV1,
    pub support_evidence: Option<MeubEvidenceReferenceV1>,
    pub moment_evidence: Option<MeubEvidenceReferenceV1>,
    pub source_inventory_complete: bool,
    #[serde(default)]
    pub observed_outcomes: Vec<RationalV1>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum MeubMomentAmbiguityStatusV1 {
    FeasibleExact,
    Indeterminate,
    InfeasibleInput,
    OutOfEnvelope,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MeubMomentDualCertificateV1 {
    /// Coefficients [a, b, c] for q(x) = a + b*x + c*x^2.
    pub polynomial_coefficients: [RationalV1; 3],
    /// Non-negative pointwise slack for the bound direction at each support point.
    pub per_support_slacks: Vec<RationalV1>,
    /// a + b*mean + c*raw_second_moment; equal to the certified bound.
    pub dual_objective: RationalV1,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MeubMomentAmbiguityReportV1 {
    pub schema: String,
    pub status: MeubMomentAmbiguityStatusV1,
    pub measurand_id: String,
    pub unit: String,
    pub objective_id: String,
    pub canonical_support: Vec<RationalV1>,
    pub lower_bound: Option<RationalV1>,
    pub upper_bound: Option<RationalV1>,
    pub lower_witness_masses: Vec<RationalV1>,
    pub upper_witness_masses: Vec<RationalV1>,
    pub lower_dual_certificate: Option<MeubMomentDualCertificateV1>,
    pub upper_dual_certificate: Option<MeubMomentDualCertificateV1>,
    pub reasons: Vec<String>,
    pub input_sha256: String,
    pub report_sha256: String,
}

#[derive(Debug, Error)]
pub enum MeubMomentAmbiguityErrorV1 {
    #[error("invalid MEUB moment-ambiguity input: {0}")]
    InvalidInput(String),
    #[error("exact rational arithmetic overflowed; no bound was produced")]
    ArithmeticOverflow,
    #[error("serialization failed: {0}")]
    Serialization(String),
    #[error("a feasible primal optimum was found but no exact dual certificate was constructed")]
    CertificateFailure,
}

#[derive(Clone, Debug)]
struct CanonicalSupportV1 {
    points: Vec<MeubMomentSupportPointV1>,
}

fn validate_and_canonicalize_v1(
    input: &MeubMomentAmbiguityInputV1,
) -> Result<CanonicalSupportV1, MeubMomentAmbiguityErrorV1> {
    if input.schema != MEUB_MOMENT_AMBIGUITY_INPUT_SCHEMA_V1 {
        return Err(MeubMomentAmbiguityErrorV1::InvalidInput(
            "unsupported MEUB moment-ambiguity schema".into(),
        ));
    }
    for (value, field) in [
        (&input.measurand_id, "measurand_id"),
        (&input.unit, "unit"),
        (&input.squared_unit, "squared_unit"),
        (&input.objective_id, "objective_id"),
    ] {
        if value.trim().is_empty() {
            return Err(MeubMomentAmbiguityErrorV1::InvalidInput(format!(
                "{field} must not be empty"
            )));
        }
    }
    if input.squared_unit != format!("{}^2", input.unit) {
        return Err(MeubMomentAmbiguityErrorV1::InvalidInput(
            "squared_unit must equal unit followed by ^2 in v0.1".into(),
        ));
    }
    if !(MEUB_MOMENT_AMBIGUITY_MIN_SUPPORT_V1..=MEUB_MOMENT_AMBIGUITY_MAX_SUPPORT_V1)
        .contains(&input.support.len())
    {
        return Err(MeubMomentAmbiguityErrorV1::InvalidInput(format!(
            "support size must be in {}..={}",
            MEUB_MOMENT_AMBIGUITY_MIN_SUPPORT_V1, MEUB_MOMENT_AMBIGUITY_MAX_SUPPORT_V1
        )));
    }
    if !input.raw_second_moment.is_non_negative() {
        return Err(MeubMomentAmbiguityErrorV1::InvalidInput(
            "raw second moment must be non-negative".into(),
        ));
    }
    let zero = RationalV1::from_integer(0);
    let one = RationalV1::from_integer(1);
    let mut points = input.support.clone();
    for point in &points {
        if point.objective_value.checked_cmp(zero)? == Ordering::Less
            || point.objective_value.checked_cmp(one)? == Ordering::Greater
        {
            return Err(MeubMomentAmbiguityErrorV1::InvalidInput(
                "objective values must lie in [0, 1]".into(),
            ));
        }
    }
    // Stable insertion sort with checked exact comparisons.
    for index in 1..points.len() {
        let mut cursor = index;
        while cursor > 0 {
            match points[cursor - 1].value.checked_cmp(points[cursor].value)? {
                Ordering::Less => break,
                Ordering::Equal => {
                    return Err(MeubMomentAmbiguityErrorV1::InvalidInput(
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

fn digest_serializable_v1<T: Serialize>(
    domain: &str,
    value: &T,
) -> Result<String, MeubMomentAmbiguityErrorV1> {
    let encoded = serde_json::to_vec(value)
        .map_err(|error| MeubMomentAmbiguityErrorV1::Serialization(error.to_string()))?;
    let mut hasher = Sha256::new();
    hasher.update(domain.as_bytes());
    hasher.update([0_u8]);
    hasher.update(encoded);
    Ok(format!("{:x}", hasher.finalize()))
}

fn seal_report_v1(
    mut report: MeubMomentAmbiguityReportV1,
) -> Result<MeubMomentAmbiguityReportV1, MeubMomentAmbiguityErrorV1> {
    report.report_sha256.clear();
    report.report_sha256 =
        digest_serializable_v1("symthaea.semi.meub-moment-ambiguity-report.v1", &report)?;
    Ok(report)
}

struct MeubMomentAmbiguityReportFieldsV1 {
    status: MeubMomentAmbiguityStatusV1,
    canonical_support: Vec<RationalV1>,
    lower_bound: Option<RationalV1>,
    upper_bound: Option<RationalV1>,
    lower_witness_masses: Vec<RationalV1>,
    upper_witness_masses: Vec<RationalV1>,
    lower_dual_certificate: Option<MeubMomentDualCertificateV1>,
    upper_dual_certificate: Option<MeubMomentDualCertificateV1>,
    reasons: Vec<String>,
}

fn make_report_v1(
    input: &MeubMomentAmbiguityInputV1,
    fields: MeubMomentAmbiguityReportFieldsV1,
) -> Result<MeubMomentAmbiguityReportV1, MeubMomentAmbiguityErrorV1> {
    let MeubMomentAmbiguityReportFieldsV1 {
        status,
        canonical_support,
        lower_bound,
        upper_bound,
        lower_witness_masses,
        upper_witness_masses,
        lower_dual_certificate,
        upper_dual_certificate,
        reasons,
    } = fields;
    let input_sha256 =
        digest_serializable_v1("symthaea.semi.meub-moment-ambiguity-input.v1", input)?;
    seal_report_v1(MeubMomentAmbiguityReportV1 {
        schema: MEUB_MOMENT_AMBIGUITY_REPORT_SCHEMA_V1.into(),
        status,
        measurand_id: input.measurand_id.clone(),
        unit: input.unit.clone(),
        objective_id: input.objective_id.clone(),
        canonical_support,
        lower_bound,
        upper_bound,
        lower_witness_masses,
        upper_witness_masses,
        lower_dual_certificate,
        upper_dual_certificate,
        reasons,
        input_sha256,
        report_sha256: String::new(),
    })
}

fn determinant_3_v1(
    matrix: [[RationalV1; 3]; 3],
) -> Result<RationalV1, MeubMomentAmbiguityErrorV1> {
    let first_minor = matrix[1][1]
        .checked_mul(matrix[2][2])?
        .checked_sub(matrix[1][2].checked_mul(matrix[2][1])?)?;
    let second_minor = matrix[1][0]
        .checked_mul(matrix[2][2])?
        .checked_sub(matrix[1][2].checked_mul(matrix[2][0])?)?;
    let third_minor = matrix[1][0]
        .checked_mul(matrix[2][1])?
        .checked_sub(matrix[1][1].checked_mul(matrix[2][0])?)?;
    matrix[0][0]
        .checked_mul(first_minor)?
        .checked_sub(matrix[0][1].checked_mul(second_minor)?)?
        .checked_add(matrix[0][2].checked_mul(third_minor)?)
}

fn solve_three_point_basis_v1(
    x: [RationalV1; 3],
    mean: RationalV1,
    raw_second_moment: RationalV1,
) -> Result<Option<[RationalV1; 3]>, MeubMomentAmbiguityErrorV1> {
    let one = RationalV1::from_integer(1);
    let matrix = [
        [one, one, one],
        [x[0], x[1], x[2]],
        [x[0].squared()?, x[1].squared()?, x[2].squared()?],
    ];
    let determinant = determinant_3_v1(matrix)?;
    if determinant.is_zero() {
        return Ok(None);
    }
    let mut masses = [RationalV1::from_integer(0); 3];
    for column in 0..3 {
        let mut replaced = matrix;
        replaced[0][column] = one;
        replaced[1][column] = mean;
        replaced[2][column] = raw_second_moment;
        masses[column] = determinant_3_v1(replaced)?.checked_div(determinant)?;
    }
    Ok(Some(masses))
}

fn candidate_closes_moments_v1(
    support: &[MeubMomentSupportPointV1],
    masses: &[RationalV1],
    mean: RationalV1,
    raw_second_moment: RationalV1,
) -> Result<bool, MeubMomentAmbiguityErrorV1> {
    let zero = RationalV1::from_integer(0);
    let one = RationalV1::from_integer(1);
    let mut mass_sum = zero;
    let mut first_moment = zero;
    let mut second_moment = zero;
    for (point, mass) in support.iter().zip(masses.iter()) {
        if mass.checked_cmp(zero)? == Ordering::Less {
            return Ok(false);
        }
        mass_sum = mass_sum.checked_add(*mass)?;
        first_moment = first_moment.checked_add(mass.checked_mul(point.value)?)?;
        second_moment = second_moment.checked_add(mass.checked_mul(point.value.squared()?)?)?;
    }
    Ok(mass_sum == one && first_moment == mean && second_moment == raw_second_moment)
}

fn objective_value_v1(
    support: &[MeubMomentSupportPointV1],
    masses: &[RationalV1],
) -> Result<RationalV1, MeubMomentAmbiguityErrorV1> {
    let mut value = RationalV1::from_integer(0);
    for (point, mass) in support.iter().zip(masses.iter()) {
        value = value.checked_add(mass.checked_mul(point.objective_value)?)?;
    }
    Ok(value)
}

fn dual_polynomial_coefficients_v1(
    support: &[MeubMomentSupportPointV1],
    indices: [usize; 3],
) -> Result<[RationalV1; 3], MeubMomentAmbiguityErrorV1> {
    let one = RationalV1::from_integer(1);
    let x = [
        support[indices[0]].value,
        support[indices[1]].value,
        support[indices[2]].value,
    ];
    // Rows are support points; columns are the coefficients of 1, x, x^2.
    let matrix = [
        [one, x[0], x[0].squared()?],
        [one, x[1], x[1].squared()?],
        [one, x[2], x[2].squared()?],
    ];
    let determinant = determinant_3_v1(matrix)?;
    if determinant.is_zero() {
        return Err(MeubMomentAmbiguityErrorV1::CertificateFailure);
    }
    let mut coefficients = [RationalV1::from_integer(0); 3];
    for column in 0..3 {
        let mut replaced = matrix;
        for row in 0..3 {
            replaced[row][column] = support[indices[row]].objective_value;
        }
        coefficients[column] = determinant_3_v1(replaced)?.checked_div(determinant)?;
    }
    Ok(coefficients)
}

fn dual_certificate_for_basis_v1(
    support: &[MeubMomentSupportPointV1],
    indices: [usize; 3],
    mean: RationalV1,
    raw_second_moment: RationalV1,
    primal_objective: RationalV1,
    is_lower_bound: bool,
) -> Result<Option<MeubMomentDualCertificateV1>, MeubMomentAmbiguityErrorV1> {
    let coefficients = dual_polynomial_coefficients_v1(support, indices)?;
    let mut dual_objective = coefficients[0].checked_add(coefficients[1].checked_mul(mean)?)?;
    dual_objective = dual_objective.checked_add(coefficients[2].checked_mul(raw_second_moment)?)?;
    if dual_objective != primal_objective {
        return Ok(None);
    }

    let zero = RationalV1::from_integer(0);
    let mut slacks = Vec::with_capacity(support.len());
    for point in support {
        let mut polynomial =
            coefficients[0].checked_add(coefficients[1].checked_mul(point.value)?)?;
        polynomial =
            polynomial.checked_add(coefficients[2].checked_mul(point.value.squared()?)?)?;
        let slack = if is_lower_bound {
            point.objective_value.checked_sub(polynomial)?
        } else {
            polynomial.checked_sub(point.objective_value)?
        };
        if slack.checked_cmp(zero)? == Ordering::Less {
            return Ok(None);
        }
        slacks.push(slack);
    }
    Ok(Some(MeubMomentDualCertificateV1 {
        polynomial_coefficients: coefficients,
        per_support_slacks: slacks,
        dual_objective,
    }))
}

fn verify_primal_witness_v1(
    support: &[MeubMomentSupportPointV1],
    masses: &[RationalV1],
    mean: RationalV1,
    raw_second_moment: RationalV1,
    expected_objective: RationalV1,
) -> Result<bool, MeubMomentAmbiguityErrorV1> {
    if masses.len() != support.len()
        || !candidate_closes_moments_v1(support, masses, mean, raw_second_moment)?
    {
        return Ok(false);
    }
    Ok(objective_value_v1(support, masses)? == expected_objective)
}

fn verify_dual_certificate_v1(
    support: &[MeubMomentSupportPointV1],
    certificate: &MeubMomentDualCertificateV1,
    mean: RationalV1,
    raw_second_moment: RationalV1,
    expected_bound: RationalV1,
    is_lower_bound: bool,
) -> Result<bool, MeubMomentAmbiguityErrorV1> {
    if certificate.per_support_slacks.len() != support.len() {
        return Ok(false);
    }
    let coefficients = certificate.polynomial_coefficients;
    let mut dual_objective = coefficients[0].checked_add(coefficients[1].checked_mul(mean)?)?;
    dual_objective = dual_objective.checked_add(coefficients[2].checked_mul(raw_second_moment)?)?;
    if dual_objective != expected_bound || certificate.dual_objective != expected_bound {
        return Ok(false);
    }
    let zero = RationalV1::from_integer(0);
    for (point, supplied_slack) in support.iter().zip(certificate.per_support_slacks.iter()) {
        let mut polynomial =
            coefficients[0].checked_add(coefficients[1].checked_mul(point.value)?)?;
        polynomial =
            polynomial.checked_add(coefficients[2].checked_mul(point.value.squared()?)?)?;
        let expected_slack = if is_lower_bound {
            point.objective_value.checked_sub(polynomial)?
        } else {
            polynomial.checked_sub(point.objective_value)?
        };
        if expected_slack.checked_cmp(zero)? == Ordering::Less || expected_slack != *supplied_slack
        {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Exact mathematical solver for known-answer fixtures. This intentionally
/// bypasses physical evidence admission; production callers use evaluate_*.
pub fn solve_meub_moment_ambiguity_v1(
    input: &MeubMomentAmbiguityInputV1,
) -> Result<MeubMomentAmbiguityReportV1, MeubMomentAmbiguityErrorV1> {
    let canonical = validate_and_canonicalize_v1(input)?;
    let support = &canonical.points;

    for outcome in &input.observed_outcomes {
        if !support.iter().any(|point| point.value == *outcome) {
            return make_report_v1(
                input,
                MeubMomentAmbiguityReportFieldsV1 {
                    status: MeubMomentAmbiguityStatusV1::OutOfEnvelope,
                    canonical_support: support.iter().map(|point| point.value).collect(),
                    lower_bound: None,
                    upper_bound: None,
                    lower_witness_masses: Vec::new(),
                    upper_witness_masses: Vec::new(),
                    lower_dual_certificate: None,
                    upper_dual_certificate: None,
                    reasons: vec!["OBSERVED_OUTCOME_OUTSIDE_DECLARED_FINITE_SUPPORT".into()],
                },
            );
        }
    }

    let zero = RationalV1::from_integer(0);
    let mut feasible_basis_found = false;
    let mut best_lower: Option<(RationalV1, Vec<RationalV1>, MeubMomentDualCertificateV1)> = None;
    let mut best_upper: Option<(RationalV1, Vec<RationalV1>, MeubMomentDualCertificateV1)> = None;

    // Every vertex of this rank-three equality polytope has at most three
    // non-zero masses. With support <= 8, exhaustive basis enumeration is small.
    for first in 0..support.len() {
        for second in (first + 1)..support.len() {
            for third in (second + 1)..support.len() {
                let indices = [first, second, third];
                let x = [
                    support[first].value,
                    support[second].value,
                    support[third].value,
                ];
                let Some(basis_masses) =
                    solve_three_point_basis_v1(x, input.mean, input.raw_second_moment)?
                else {
                    continue;
                };
                let mut masses = vec![zero; support.len()];
                masses[first] = basis_masses[0];
                masses[second] = basis_masses[1];
                masses[third] = basis_masses[2];
                if !candidate_closes_moments_v1(
                    support,
                    &masses,
                    input.mean,
                    input.raw_second_moment,
                )? {
                    continue;
                }
                feasible_basis_found = true;
                let objective = objective_value_v1(support, &masses)?;

                if let Some(certificate) = dual_certificate_for_basis_v1(
                    support,
                    indices,
                    input.mean,
                    input.raw_second_moment,
                    objective,
                    true,
                )? {
                    match &best_lower {
                        None => best_lower = Some((objective, masses.clone(), certificate)),
                        Some((current, _, _))
                            if objective.checked_cmp(*current)? == Ordering::Less =>
                        {
                            best_lower = Some((objective, masses.clone(), certificate));
                        }
                        _ => {}
                    }
                }

                if let Some(certificate) = dual_certificate_for_basis_v1(
                    support,
                    indices,
                    input.mean,
                    input.raw_second_moment,
                    objective,
                    false,
                )? {
                    match &best_upper {
                        None => best_upper = Some((objective, masses, certificate)),
                        Some((current, _, _))
                            if objective.checked_cmp(*current)? == Ordering::Greater =>
                        {
                            best_upper = Some((objective, masses, certificate));
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    if !feasible_basis_found {
        return make_report_v1(
            input,
            MeubMomentAmbiguityReportFieldsV1 {
                status: MeubMomentAmbiguityStatusV1::InfeasibleInput,
                canonical_support: support.iter().map(|point| point.value).collect(),
                lower_bound: None,
                upper_bound: None,
                lower_witness_masses: Vec::new(),
                upper_witness_masses: Vec::new(),
                lower_dual_certificate: None,
                upper_dual_certificate: None,
                reasons: vec!["NO_NONNEGATIVE_MOMENT_CLOSING_BASIS_EXISTS".into()],
            },
        );
    }

    match (best_lower, best_upper) {
        (
            Some((lower, lower_witness, lower_certificate)),
            Some((upper, upper_witness, upper_certificate)),
        ) => make_report_v1(
            input,
            MeubMomentAmbiguityReportFieldsV1 {
                status: MeubMomentAmbiguityStatusV1::FeasibleExact,
                canonical_support: support.iter().map(|point| point.value).collect(),
                lower_bound: Some(lower),
                upper_bound: Some(upper),
                lower_witness_masses: lower_witness,
                upper_witness_masses: upper_witness,
                lower_dual_certificate: Some(lower_certificate),
                upper_dual_certificate: Some(upper_certificate),
                reasons: Vec::new(),
            },
        ),
        _ => Err(MeubMomentAmbiguityErrorV1::CertificateFailure),
    }
}

fn valid_sha256_v1(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn evidence_is_qualified_v1(
    evidence: &Option<MeubEvidenceReferenceV1>,
    field: &str,
    reasons: &mut Vec<String>,
) -> bool {
    let Some(evidence) = evidence else {
        reasons.push(format!("{field}_EVIDENCE_MISSING"));
        return false;
    };
    if evidence.evidence_ref.trim().is_empty() {
        reasons.push(format!("{field}_EVIDENCE_REFERENCE_MISSING"));
        return false;
    }
    if !valid_sha256_v1(&evidence.evidence_sha256) {
        reasons.push(format!("{field}_EVIDENCE_DIGEST_INVALID"));
        return false;
    }
    if evidence.qualification != MeubEvidenceQualificationV1::Qualified {
        reasons.push(format!("{field}_EVIDENCE_NOT_CURRENTLY_QUALIFIED"));
        return false;
    }
    true
}

/// Evidence-gated evaluation. Missing, unknown, revoked or malformed
/// qualification references produce INDETERMINATE, never numeric bounds.
pub fn evaluate_meub_moment_ambiguity_v1(
    input: &MeubMomentAmbiguityInputV1,
) -> Result<MeubMomentAmbiguityReportV1, MeubMomentAmbiguityErrorV1> {
    let canonical = validate_and_canonicalize_v1(input)?;
    let support: Vec<RationalV1> = canonical.points.iter().map(|point| point.value).collect();
    let mut reasons = Vec::new();
    let support_qualified =
        evidence_is_qualified_v1(&input.support_evidence, "SUPPORT", &mut reasons);
    let moments_qualified =
        evidence_is_qualified_v1(&input.moment_evidence, "MOMENT", &mut reasons);
    if !input.source_inventory_complete {
        reasons.push("SOURCE_INVENTORY_INCOMPLETE".into());
    }
    if !support_qualified || !moments_qualified || !input.source_inventory_complete {
        return make_report_v1(
            input,
            MeubMomentAmbiguityReportFieldsV1 {
                status: MeubMomentAmbiguityStatusV1::Indeterminate,
                canonical_support: support,
                lower_bound: None,
                upper_bound: None,
                lower_witness_masses: Vec::new(),
                upper_witness_masses: Vec::new(),
                lower_dual_certificate: None,
                upper_dual_certificate: None,
                reasons,
            },
        );
    }
    solve_meub_moment_ambiguity_v1(input)
}

pub fn verify_optimality_certificates_v1(
    input: &MeubMomentAmbiguityInputV1,
    report: &MeubMomentAmbiguityReportV1,
) -> Result<bool, MeubMomentAmbiguityErrorV1> {
    if report.status != MeubMomentAmbiguityStatusV1::FeasibleExact {
        return Ok(false);
    }
    let canonical = validate_and_canonicalize_v1(input)?;
    let support = &canonical.points;
    let (
        Some(lower),
        Some(upper),
        Some(lower_witness),
        Some(upper_witness),
        Some(lower_certificate),
        Some(upper_certificate),
    ) = (
        report.lower_bound,
        report.upper_bound,
        Some(&report.lower_witness_masses),
        Some(&report.upper_witness_masses),
        report.lower_dual_certificate.as_ref(),
        report.upper_dual_certificate.as_ref(),
    )
    else {
        return Ok(false);
    };
    if report.canonical_support != support.iter().map(|point| point.value).collect::<Vec<_>>() {
        return Ok(false);
    }
    if !verify_primal_witness_v1(
        support,
        lower_witness,
        input.mean,
        input.raw_second_moment,
        lower,
    )? || !verify_primal_witness_v1(
        support,
        upper_witness,
        input.mean,
        input.raw_second_moment,
        upper,
    )? {
        return Ok(false);
    }
    if !verify_dual_certificate_v1(
        support,
        lower_certificate,
        input.mean,
        input.raw_second_moment,
        lower,
        true,
    )? || !verify_dual_certificate_v1(
        support,
        upper_certificate,
        input.mean,
        input.raw_second_moment,
        upper,
        false,
    )? {
        return Ok(false);
    }
    let expected_input_digest =
        digest_serializable_v1("symthaea.semi.meub-moment-ambiguity-input.v1", input)?;
    Ok(report.input_sha256 == expected_input_digest && verify_report_digest_v1(report)?)
}

pub fn verify_meub_moment_ambiguity_report_v1(
    input: &MeubMomentAmbiguityInputV1,
    report: &MeubMomentAmbiguityReportV1,
) -> Result<bool, MeubMomentAmbiguityErrorV1> {
    let expected = evaluate_meub_moment_ambiguity_v1(input)?;
    Ok(&expected == report && verify_optimality_certificates_v1(input, report)?)
}

pub fn verify_report_digest_v1(
    report: &MeubMomentAmbiguityReportV1,
) -> Result<bool, MeubMomentAmbiguityErrorV1> {
    let mut candidate = report.clone();
    let supplied = candidate.report_sha256.clone();
    candidate.report_sha256.clear();
    let expected =
        digest_serializable_v1("symthaea.semi.meub-moment-ambiguity-report.v1", &candidate)?;
    Ok(valid_sha256_v1(&supplied) && supplied == expected)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(numerator: i128, denominator: i128) -> RationalV1 {
        RationalV1::new(numerator, denominator).unwrap()
    }

    fn fixture_input() -> MeubMomentAmbiguityInputV1 {
        let support_values = [-2, -1, 0, 1, 2];
        let objective_values = [1, 0, 0, 0, 1];
        MeubMomentAmbiguityInputV1 {
            schema: MEUB_MOMENT_AMBIGUITY_INPUT_SCHEMA_V1.into(),
            measurand_id: "synthetic_scalar_X".into(),
            unit: "nm".into(),
            squared_unit: "nm^2".into(),
            objective_id: "ABS_SPEC_LIMIT_2NM".into(),
            support: support_values
                .into_iter()
                .zip(objective_values)
                .map(|(value, objective_value)| MeubMomentSupportPointV1 {
                    value: RationalV1::from_integer(value),
                    objective_value: RationalV1::from_integer(objective_value),
                })
                .collect(),
            mean: q(0, 1),
            raw_second_moment: q(1, 1),
            support_evidence: None,
            moment_evidence: None,
            source_inventory_complete: false,
            observed_outcomes: Vec::new(),
        }
    }

    fn qualified_reference(name: &str) -> MeubEvidenceReferenceV1 {
        MeubEvidenceReferenceV1 {
            evidence_ref: format!("fixture://meub/{name}"),
            evidence_sha256: "a".repeat(64),
            qualification: MeubEvidenceQualificationV1::Qualified,
        }
    }

    fn qualified_input() -> MeubMomentAmbiguityInputV1 {
        let mut input = fixture_input();
        input.support_evidence = Some(qualified_reference("support"));
        input.moment_evidence = Some(qualified_reference("moments"));
        input.source_inventory_complete = true;
        input
    }

    #[test]
    fn finite_support_known_answer_has_sharp_zero_to_quarter_bounds() {
        let report = solve_meub_moment_ambiguity_v1(&fixture_input()).unwrap();
        assert_eq!(report.status, MeubMomentAmbiguityStatusV1::FeasibleExact);
        assert_eq!(report.lower_bound, Some(q(0, 1)));
        assert_eq!(report.upper_bound, Some(q(1, 4)));
        assert_eq!(
            report.lower_witness_masses,
            vec![q(0, 1), q(1, 2), q(0, 1), q(1, 2), q(0, 1)]
        );
        assert_eq!(
            report.upper_witness_masses,
            vec![q(1, 8), q(0, 1), q(3, 4), q(0, 1), q(1, 8)]
        );
        let lower_certificate = report.lower_dual_certificate.as_ref().unwrap();
        assert_eq!(
            lower_certificate.polynomial_coefficients,
            [q(-1, 3), q(0, 1), q(1, 3)]
        );
        assert_eq!(lower_certificate.dual_objective, q(0, 1));
        assert_eq!(
            lower_certificate.per_support_slacks,
            vec![q(0, 1), q(0, 1), q(1, 3), q(0, 1), q(0, 1)]
        );
        let upper_certificate = report.upper_dual_certificate.as_ref().unwrap();
        assert_eq!(
            upper_certificate.polynomial_coefficients,
            [q(0, 1), q(0, 1), q(1, 4)]
        );
        assert_eq!(upper_certificate.dual_objective, q(1, 4));
        assert_eq!(
            upper_certificate.per_support_slacks,
            vec![q(0, 1), q(1, 4), q(0, 1), q(1, 4), q(0, 1)]
        );
        assert!(verify_optimality_certificates_v1(&fixture_input(), &report).unwrap());
    }

    #[test]
    fn evidence_missing_is_indeterminate_not_a_numeric_guarantee() {
        let report = evaluate_meub_moment_ambiguity_v1(&fixture_input()).unwrap();
        assert_eq!(report.status, MeubMomentAmbiguityStatusV1::Indeterminate);
        assert_eq!(report.lower_bound, None);
        assert_eq!(report.upper_bound, None);
        assert!(report.reasons.contains(&"SUPPORT_EVIDENCE_MISSING".into()));
        assert!(report.reasons.contains(&"MOMENT_EVIDENCE_MISSING".into()));
    }

    #[test]
    fn qualified_evidence_admits_the_exact_fixture() {
        let input = qualified_input();
        let report = evaluate_meub_moment_ambiguity_v1(&input).unwrap();
        assert_eq!(report.status, MeubMomentAmbiguityStatusV1::FeasibleExact);
        assert_eq!(report.lower_bound, Some(q(0, 1)));
        assert_eq!(report.upper_bound, Some(q(1, 4)));
        assert!(verify_meub_moment_ambiguity_report_v1(&input, &report).unwrap());
    }

    #[test]
    fn inconsistent_moments_are_not_repaired() {
        let mut input = fixture_input();
        input.raw_second_moment = q(5, 1);
        let report = solve_meub_moment_ambiguity_v1(&input).unwrap();
        assert_eq!(report.status, MeubMomentAmbiguityStatusV1::InfeasibleInput);
        assert_eq!(report.lower_bound, None);
        assert_eq!(report.upper_bound, None);
    }

    #[test]
    fn support_and_objective_permutation_preserves_canonical_result() {
        let original = solve_meub_moment_ambiguity_v1(&fixture_input()).unwrap();
        let mut permuted = fixture_input();
        permuted.support.reverse();
        let candidate = solve_meub_moment_ambiguity_v1(&permuted).unwrap();
        assert_eq!(candidate.lower_bound, original.lower_bound);
        assert_eq!(candidate.upper_bound, original.upper_bound);
        assert_eq!(candidate.canonical_support, original.canonical_support);
        assert_eq!(
            candidate.lower_witness_masses,
            original.lower_witness_masses
        );
        assert_eq!(
            candidate.upper_witness_masses,
            original.upper_witness_masses
        );
    }

    #[test]
    fn duplicate_support_is_rejected() {
        let mut input = fixture_input();
        input.support[4].value = input.support[3].value;
        assert!(matches!(
            solve_meub_moment_ambiguity_v1(&input),
            Err(MeubMomentAmbiguityErrorV1::InvalidInput(_))
        ));
    }

    #[test]
    fn outcome_outside_finite_support_is_explicitly_flagged() {
        let mut input = fixture_input();
        input.observed_outcomes.push(q(3, 1));
        let report = solve_meub_moment_ambiguity_v1(&input).unwrap();
        assert_eq!(report.status, MeubMomentAmbiguityStatusV1::OutOfEnvelope);
        assert_eq!(report.lower_bound, None);
        assert_eq!(report.upper_bound, None);
    }

    #[test]
    fn report_digest_tampering_is_detected() {
        let input = qualified_input();
        let mut report = evaluate_meub_moment_ambiguity_v1(&input).unwrap();
        assert!(verify_report_digest_v1(&report).unwrap());
        report.upper_bound = Some(q(1, 3));
        assert!(!verify_report_digest_v1(&report).unwrap());
    }

    #[test]
    fn rational_json_round_trip_is_exact_and_canonical() {
        let value = q(-6, -8);
        let encoded = serde_json::to_string(&value).unwrap();
        assert_eq!(encoded, "\"3/4\"");
        let decoded: RationalV1 = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, q(3, 4));
    }
}
