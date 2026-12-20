// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
//! Predictable Bernoulli audit selection from custodian-supplied random draws.
//!
//! This module implements the per-event audit decision only. It does not
//! generate entropy, choose the q-policy, adjudicate labels, or expose the
//! random draw to the candidate process. It binds each q_t to a pre-label
//! history digest and to externally frozen design/random-stream manifests.
//!
//! Probabilities use a dyadic grid with denominator 2^64 and numerator
//! multiples of 2^11. This restriction makes every returned f64 q_t exact:
//! q_t = (numerator >> 11) / 2^53. A custodian-supplied u64 draw is included
//! when draw < numerator. The q_t values are therefore exactly representable
//! and the Bernoulli sampling law has no floating-point threshold ambiguity.
//!
//! This is a with-replacement-across-time Bernoulli design, not the fixed-quota
//! SRSWOR design in stratified_audit.rs. q_t may adapt to recorded pre-label
//! history, but the q-policy and its dependence on that history must be audited
//! externally. Selected-label nonresponse is not modelled.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

use super::sowrc::SowrcObservation;

mod u128_decimal {
    use serde::de::{self, Visitor};
    use serde::{Deserializer, Serializer};
    use std::fmt;

    struct U128Visitor;

    impl<'de> Visitor<'de> for U128Visitor {
        type Value = u128;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("an unsigned 128-bit integer or decimal string")
        }

        fn visit_u64<E>(self, value: u64) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            Ok(value as u128)
        }

        fn visit_u128<E>(self, value: u128) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            Ok(value)
        }

        fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            value.parse::<u128>().map_err(E::custom)
        }

        fn visit_string<E>(self, value: String) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            self.visit_str(&value)
        }
    }

    pub fn serialize<S>(value: &u128, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&value.to_string())
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<u128, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(U128Visitor)
    }
}

mod optional_u128_decimal {
    use serde::de::{self, Visitor};
    use serde::{Deserializer, Serializer};
    use std::fmt;

    pub fn serialize<S>(value: &Option<u128>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match value {
            Some(value) => serializer.serialize_some(&value.to_string()),
            None => serializer.serialize_none(),
        }
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Option<u128>, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct OptionalU128Visitor;

        impl<'de> Visitor<'de> for OptionalU128Visitor {
            type Value = Option<u128>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("an optional unsigned 128-bit integer or decimal string")
            }

            fn visit_none<E>(self) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(None)
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(None)
            }

            fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
            where
                D: Deserializer<'de>,
            {
                super::u128_decimal::deserialize(deserializer).map(Some)
            }
        }

        deserializer.deserialize_option(OptionalU128Visitor)
    }
}

pub const PREDICTABLE_AUDIT_VERSION: &str = "symthaea-predictable-bernoulli-audit-v1";
pub const DYADIC_DENOMINATOR: u128 = 1_u128 << 64;
pub const DYADIC_NUMERATOR_STEP: u128 = 1_u128 << 11;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DyadicInclusionProbability {
    /// Numerator over the exact denominator 2^64. Must be a multiple of 2^11.
    /// The value 2^64 represents certainty and cannot be stored in a u64.
    #[serde(with = "u128_decimal")]
    pub numerator: u128,
}
/// Frozen pre-label policy that determines each event's audit inclusion chance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PredictableAuditQPolicy {
    /// The custodian supplies q_t from a separately audited pre-label schedule.
    ExternallySuppliedPrelabelSchedule,
    /// Maps a pre-label priority score into a q_t interval with positive support.
    LinearPrelabelPriority {
        minimum: DyadicInclusionProbability,
        maximum: DyadicInclusionProbability,
    },
}

impl PredictableAuditQPolicy {
    /// Score is an integer on [0, 2^53]. q_t is quantized to exact f64 dyadics.
    pub fn inclusion_probability(
        self,
        priority_score_numerator: u64,
    ) -> Result<DyadicInclusionProbability, PredictableAuditError> {
        match self {
            Self::ExternallySuppliedPrelabelSchedule => {
                Err(PredictableAuditError::QPolicyRequiresExternalSchedule)
            }
            Self::LinearPrelabelPriority { minimum, maximum } => {
                minimum.validate()?;
                maximum.validate()?;
                if maximum.numerator < minimum.numerator {
                    return Err(PredictableAuditError::InvalidQPolicyRange);
                }
                if priority_score_numerator > (1_u64 << 53) {
                    return Err(PredictableAuditError::InvalidPriorityScore(
                        priority_score_numerator,
                    ));
                }
                let width = maximum.numerator - minimum.numerator;
                let increment = width * priority_score_numerator as u128 / (1_u128 << 53);
                let raw = minimum.numerator + increment;
                let step = DYADIC_NUMERATOR_STEP;
                let numerator = raw / step * step;
                let output = DyadicInclusionProbability { numerator };
                output.validate()?;
                Ok(output)
            }
        }
    }
}

impl DyadicInclusionProbability {
    pub fn validate(self) -> Result<(), PredictableAuditError> {
        if self.numerator == 0
            || self.numerator > DYADIC_DENOMINATOR
            || self.numerator % DYADIC_NUMERATOR_STEP != 0
        {
            return Err(PredictableAuditError::InvalidProbabilityNumerator(
                self.numerator,
            ));
        }
        Ok(())
    }

    /// Exact binary64 representation because the numerator is constrained to
    /// a 53-bit dyadic significand.
    pub fn as_f64(self) -> f64 {
        (self.numerator >> 11) as f64 / (1_u64 << 53) as f64
    }

    pub fn selects(self, random_word: u64) -> bool {
        (random_word as u128) < self.numerator
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PredictableAuditDesign {
    pub design_id: String,
    pub design_manifest_ref: String,
    pub design_manifest_sha256: String,
    pub random_stream_manifest_ref: String,
    pub random_stream_manifest_sha256: String,
    /// Deterministic lower bound on every conditional q_t in this horizon.
    pub minimum_inclusion_probability: DyadicInclusionProbability,
    /// Frozen machine-readable rule for eventwise q_t.
    pub q_policy: PredictableAuditQPolicy,
    /// Optional upper bound on sum_t q_t, represented in units of 2^-64.
    /// This bounds expected audit workload on the realized pre-label path,
    /// not the number of Bernoulli selections on an individual run.
    #[serde(with = "optional_u128_decimal")]
    pub maximum_expected_selection_numerator: Option<u128>,
    /// Documents how the q-policy is computed from pre-label history.
    pub q_policy_id: String,
    pub q_policy_version: String,
}

#[derive(Debug, Clone)]
pub struct PredictableAuditEvent {
    pub sequence_number: usize,
    pub record_id: String,
    /// SHA-256 of the exact recorded pre-label history used by the q-policy.
    pub prelabel_history_sha256: String,
    /// q_t must be chosen before the current outcome is known.
    pub inclusion_probability: DyadicInclusionProbability,
    /// Pre-label priority score on [0, 2^53], used by LinearPrelabelPriority.
    pub prelabel_priority_score_numerator: u64,
    /// Supplied by the external custodian's independent random stream.
    /// This value is not included in the returned selection receipt.
    pub random_word: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PredictableAuditSelection {
    pub sequence_number: usize,
    pub record_id: String,
    pub prelabel_history_sha256: String,
    pub prelabel_priority_score_numerator: u64,
    #[serde(with = "u128_decimal")]
    pub inclusion_probability_numerator: u128,
    #[serde(with = "u128_decimal")]
    pub inclusion_probability_denominator: u128,
    pub inclusion_probability_f64_bits: u64,
    pub selected_for_adjudication: bool,
    /// Index into the external random-stream manifest. The raw draw is not
    /// returned. This selection row remains custodian-private because it does
    /// contain the selected flag.
    pub random_stream_index: usize,
}

impl PredictableAuditSelection {
    pub fn inclusion_probability(&self) -> f64 {
        f64::from_bits(self.inclusion_probability_f64_bits)
    }
}

/// Custodian-private receipt. Do not send this object or its selected flags to
/// the candidate researcher; its purpose is post-prediction audit execution
/// and independent evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PredictableAuditReceipt {
    pub receipt_version: String,
    pub design_id: String,
    pub design_manifest_ref: String,
    pub design_manifest_sha256: String,
    pub random_stream_manifest_ref: String,
    pub random_stream_manifest_sha256: String,
    pub q_policy_id: String,
    pub q_policy_version: String,
    pub q_policy: PredictableAuditQPolicy,
    #[serde(with = "u128_decimal")]
    pub minimum_inclusion_probability_numerator: u128,
    pub minimum_inclusion_probability_f64_bits: u64,
    pub population_size: usize,
    pub selected_count: usize,
    pub selected_fraction: f64,
    /// Exact sum_t q_t numerator on the shared 2^64 denominator.
    #[serde(with = "u128_decimal")]
    pub predictable_expected_selection_numerator: u128,
    /// Predictable expected number of audit selections on this realized
    /// pre-label path. Not a hard cap on the realized selected_count.
    pub predictable_expected_selected_count: f64,
    /// Complete cohort; nonselected records remain present.
    pub selections: Vec<PredictableAuditSelection>,
    pub limitations: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PredictableAuditError {
    EmptyDesignId,
    EmptyDesignManifestReference,
    InvalidDesignManifestDigest,
    EmptyRandomStreamManifestReference,
    InvalidRandomStreamManifestDigest,
    EmptyQPolicyIdentity,
    InvalidProbabilityNumerator(u128),
    ProbabilityBelowMinimum {
        sequence_number: usize,
    },
    EmptyCohort,
    EmptyRecordId,
    DuplicateRecordId(String),
    NonSequentialIndex {
        expected: usize,
        actual: usize,
    },
    InvalidPrelabelHistoryDigest {
        sequence_number: usize,
    },
    InvalidPriorityScore(u64),
    InvalidQPolicyRange,
    QPolicyRequiresExternalSchedule,
    QPolicyMismatch {
        sequence_number: usize,
    },
    ExpectedAuditBudgetExceeded {
        expected_numerator: u128,
        maximum_numerator: u128,
    },
    ExpectedAuditBudgetOverflow,
    MissingSelectedAdjudication(String),
    NonSelectedRecordAdjudicated(String),
    UnknownAdjudicationRecord(String),
    InvalidNonconformityScore(String),
}

impl std::fmt::Display for PredictableAuditError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyDesignId => write!(formatter, "audit design ID must not be empty"),
            Self::EmptyDesignManifestReference => {
                write!(
                    formatter,
                    "audit design manifest reference must not be empty"
                )
            }
            Self::InvalidDesignManifestDigest => {
                write!(formatter, "audit design manifest SHA-256 is invalid")
            }
            Self::EmptyRandomStreamManifestReference => {
                write!(
                    formatter,
                    "random stream manifest reference must not be empty"
                )
            }
            Self::InvalidRandomStreamManifestDigest => {
                write!(formatter, "random stream manifest SHA-256 is invalid")
            }
            Self::EmptyQPolicyIdentity => {
                write!(formatter, "q-policy ID and version must not be empty")
            }
            Self::InvalidProbabilityNumerator(value) => {
                write!(formatter, "invalid dyadic inclusion numerator: {value}")
            }
            Self::ProbabilityBelowMinimum { sequence_number } => {
                write!(
                    formatter,
                    "q_t is below the declared floor at sequence {sequence_number}"
                )
            }
            Self::EmptyCohort => write!(formatter, "predictable audit cohort must not be empty"),
            Self::EmptyRecordId => write!(formatter, "audit record ID must not be empty"),
            Self::DuplicateRecordId(id) => write!(formatter, "duplicate audit record ID: {id}"),
            Self::NonSequentialIndex { expected, actual } => write!(
                formatter,
                "audit sequence mismatch: expected {expected}, got {actual}"
            ),
            Self::InvalidPrelabelHistoryDigest { sequence_number } => write!(
                formatter,
                "invalid pre-label history SHA-256 at sequence {sequence_number}"
            ),
            Self::InvalidPriorityScore(score) => {
                write!(
                    formatter,
                    "pre-label priority score is outside [0, 2^53]: {score}"
                )
            }
            Self::InvalidQPolicyRange => {
                write!(formatter, "pre-label q-policy maximum is below its minimum")
            }
            Self::QPolicyRequiresExternalSchedule => {
                write!(
                    formatter,
                    "external q-policy requires the custodian-supplied q_t schedule"
                )
            }
            Self::QPolicyMismatch { sequence_number } => write!(
                formatter,
                "event q_t does not match the frozen pre-label q-policy at sequence {sequence_number}"
            ),
            Self::ExpectedAuditBudgetExceeded {
                expected_numerator,
                maximum_numerator,
            } => write!(
                formatter,
                "predictable expected audit workload {expected_numerator}/2^64 exceeds budget {maximum_numerator}/2^64"
            ),
            Self::ExpectedAuditBudgetOverflow => {
                write!(
                    formatter,
                    "predictable expected audit workload numerator overflowed"
                )
            }
            Self::MissingSelectedAdjudication(id) => {
                write!(
                    formatter,
                    "selected audit event has no independent label: {id}"
                )
            }
            Self::NonSelectedRecordAdjudicated(id) => {
                write!(
                    formatter,
                    "nonselected audit event unexpectedly has a label: {id}"
                )
            }
            Self::UnknownAdjudicationRecord(id) => {
                write!(
                    formatter,
                    "adjudication references unknown audit record: {id}"
                )
            }
            Self::InvalidNonconformityScore(id) => {
                write!(
                    formatter,
                    "true-label nonconformity is invalid for audit record: {id}"
                )
            }
        }
    }
}

impl std::error::Error for PredictableAuditError {}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Execute a complete predictable Bernoulli audit schedule using custodian
/// supplied random words. The q_t value and pre-label history digest are
/// recorded before the current outcome; the draw itself stays out of the
/// returned receipt.
///
/// The result is a randomized audit request schedule. SOWRC may use q_t as its
/// predictable inclusion probability only when every selected request yields
/// an independent label and the external design satisfies conditional
/// ignorability. Nonresponse is a separate selection mechanism and must not be
/// silently treated as a successful audit.
impl PredictableAuditReceipt {
    /// Convert the custodian-only selection receipt and completed independent
    /// labels into the exact ordered SOWRC input. Every selected event must
    /// have one score, and nonselected events must not have one.
    ///
    /// The resulting vector is for the evaluator only, never the candidate.
    pub fn to_sowrc_observations(
        &self,
        true_label_nonconformity_by_record: &BTreeMap<String, f64>,
    ) -> Result<Vec<SowrcObservation>, PredictableAuditError> {
        let selected_ids: HashSet<&str> = self
            .selections
            .iter()
            .filter(|selection| selection.selected_for_adjudication)
            .map(|selection| selection.record_id.as_str())
            .collect();

        for id in true_label_nonconformity_by_record.keys() {
            if !self
                .selections
                .iter()
                .any(|selection| selection.record_id.as_str() == id.as_str())
            {
                return Err(PredictableAuditError::UnknownAdjudicationRecord(id.clone()));
            }
            if !selected_ids.contains(id.as_str()) {
                return Err(PredictableAuditError::NonSelectedRecordAdjudicated(
                    id.clone(),
                ));
            }
        }

        let mut observations = Vec::with_capacity(self.selections.len());
        for selection in &self.selections {
            let score = true_label_nonconformity_by_record
                .get(&selection.record_id)
                .copied();
            if selection.selected_for_adjudication && score.is_none() {
                return Err(PredictableAuditError::MissingSelectedAdjudication(
                    selection.record_id.clone(),
                ));
            }
            if let Some(value) = score {
                if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                    return Err(PredictableAuditError::InvalidNonconformityScore(
                        selection.record_id.clone(),
                    ));
                }
            }
            observations.push(SowrcObservation {
                sequence_number: selection.sequence_number,
                record_id: selection.record_id.clone(),
                inclusion_probability: selection.inclusion_probability(),
                label_observed: selection.selected_for_adjudication,
                true_label_nonconformity: score,
            });
        }
        Ok(observations)
    }
}

pub fn build_predictable_audit_receipt(
    events: &[PredictableAuditEvent],
    design: &PredictableAuditDesign,
) -> Result<PredictableAuditReceipt, PredictableAuditError> {
    if design.design_id.trim().is_empty() {
        return Err(PredictableAuditError::EmptyDesignId);
    }
    if design.design_manifest_ref.trim().is_empty() {
        return Err(PredictableAuditError::EmptyDesignManifestReference);
    }
    if !is_sha256_hex(&design.design_manifest_sha256) {
        return Err(PredictableAuditError::InvalidDesignManifestDigest);
    }
    if design.random_stream_manifest_ref.trim().is_empty() {
        return Err(PredictableAuditError::EmptyRandomStreamManifestReference);
    }
    if !is_sha256_hex(&design.random_stream_manifest_sha256) {
        return Err(PredictableAuditError::InvalidRandomStreamManifestDigest);
    }
    if design.q_policy_id.trim().is_empty() || design.q_policy_version.trim().is_empty() {
        return Err(PredictableAuditError::EmptyQPolicyIdentity);
    }
    design.minimum_inclusion_probability.validate()?;
    if let PredictableAuditQPolicy::LinearPrelabelPriority { minimum, maximum } = design.q_policy {
        minimum.validate()?;
        maximum.validate()?;
        if minimum.numerator != design.minimum_inclusion_probability.numerator
            || maximum.numerator < minimum.numerator
        {
            return Err(PredictableAuditError::InvalidQPolicyRange);
        }
    }
    if events.is_empty() {
        return Err(PredictableAuditError::EmptyCohort);
    }

    let mut record_ids = HashSet::with_capacity(events.len());
    let mut selections = Vec::with_capacity(events.len());
    let mut selected_count = 0usize;
    let mut predictable_expected_selection_numerator = 0_u128;

    for (index, event) in events.iter().enumerate() {
        if event.sequence_number != index {
            return Err(PredictableAuditError::NonSequentialIndex {
                expected: index,
                actual: event.sequence_number,
            });
        }
        if event.record_id.trim().is_empty() {
            return Err(PredictableAuditError::EmptyRecordId);
        }
        if !record_ids.insert(event.record_id.as_str()) {
            return Err(PredictableAuditError::DuplicateRecordId(
                event.record_id.clone(),
            ));
        }
        if !is_sha256_hex(&event.prelabel_history_sha256) {
            return Err(PredictableAuditError::InvalidPrelabelHistoryDigest {
                sequence_number: index,
            });
        }
        if event.prelabel_priority_score_numerator > (1_u64 << 53) {
            return Err(PredictableAuditError::InvalidPriorityScore(
                event.prelabel_priority_score_numerator,
            ));
        }
        event.inclusion_probability.validate()?;
        if event.inclusion_probability.numerator < design.minimum_inclusion_probability.numerator {
            return Err(PredictableAuditError::ProbabilityBelowMinimum {
                sequence_number: index,
            });
        }

        if let PredictableAuditQPolicy::LinearPrelabelPriority { .. } = design.q_policy {
            let expected = design
                .q_policy
                .inclusion_probability(event.prelabel_priority_score_numerator)?;
            if expected.numerator != event.inclusion_probability.numerator {
                return Err(PredictableAuditError::QPolicyMismatch {
                    sequence_number: index,
                });
            }
        }

        predictable_expected_selection_numerator = predictable_expected_selection_numerator
            .checked_add(event.inclusion_probability.numerator)
            .ok_or(PredictableAuditError::ExpectedAuditBudgetOverflow)?;
        if let Some(maximum) = design.maximum_expected_selection_numerator {
            if predictable_expected_selection_numerator > maximum {
                return Err(PredictableAuditError::ExpectedAuditBudgetExceeded {
                    expected_numerator: predictable_expected_selection_numerator,
                    maximum_numerator: maximum,
                });
            }
        }

        let selected = event.inclusion_probability.selects(event.random_word);
        if selected {
            selected_count += 1;
        }
        selections.push(PredictableAuditSelection {
            sequence_number: index,
            record_id: event.record_id.clone(),
            prelabel_history_sha256: event.prelabel_history_sha256.clone(),
            prelabel_priority_score_numerator: event.prelabel_priority_score_numerator,
            inclusion_probability_numerator: event.inclusion_probability.numerator,
            inclusion_probability_denominator: DYADIC_DENOMINATOR,
            inclusion_probability_f64_bits: event.inclusion_probability.as_f64().to_bits(),
            selected_for_adjudication: selected,
            random_stream_index: index,
        });
    }

    Ok(PredictableAuditReceipt {
        receipt_version: PREDICTABLE_AUDIT_VERSION.to_owned(),
        design_id: design.design_id.clone(),
        design_manifest_ref: design.design_manifest_ref.clone(),
        design_manifest_sha256: design.design_manifest_sha256.clone(),
        random_stream_manifest_ref: design.random_stream_manifest_ref.clone(),
        random_stream_manifest_sha256: design.random_stream_manifest_sha256.clone(),
        q_policy_id: design.q_policy_id.clone(),
        q_policy_version: design.q_policy_version.clone(),
        q_policy: design.q_policy,
        minimum_inclusion_probability_numerator: design.minimum_inclusion_probability.numerator,
        minimum_inclusion_probability_f64_bits: design
            .minimum_inclusion_probability
            .as_f64()
            .to_bits(),
        population_size: events.len(),
        selected_count,
        selected_fraction: selected_count as f64 / events.len() as f64,
        predictable_expected_selection_numerator,
        predictable_expected_selected_count: predictable_expected_selection_numerator as f64
            / DYADIC_DENOMINATOR as f64,
        selections,
        limitations: vec![
            concat!(
                "Random words are supplied by an external custodian; this module does ",
                "not generate entropy or authenticate the random stream."
            )
            .to_owned(),
            concat!(
                "The q-policy and its dependence on the committed pre-label history ",
                "must be audited externally; the receipt cannot prove predictability."
            )
            .to_owned(),
            concat!(
                "Selection is a request for an independent label. Selected-label ",
                "nonresponse is a separate observation mechanism and invalidates direct ",
                "use of q_t unless modelled."
            )
            .to_owned(),
            concat!(
                "The candidate must not receive selected status or the random stream ",
                "before its predictions are frozen."
            )
            .to_owned(),
            concat!(
                "This is an independent Bernoulli-per-event audit design, not fixed-quota ",
                "SRSWOR. q_t may be history-adaptive; cross-event inclusion probabilities ",
                "are not summarized by a simple product when q_t depends on prior observations."
            )
            .to_owned(),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digest(byte: char) -> String {
        std::iter::repeat_n(byte, 64).collect()
    }

    fn design() -> PredictableAuditDesign {
        PredictableAuditDesign {
            design_id: "predictable-audit-v1".to_owned(),
            design_manifest_ref: "custody://audit-policy/v1".to_owned(),
            design_manifest_sha256: digest('a'),
            random_stream_manifest_ref: "custody://random-stream/v1".to_owned(),
            random_stream_manifest_sha256: digest('b'),
            minimum_inclusion_probability: DyadicInclusionProbability {
                numerator: 1_u128 << 63,
            },
            q_policy: PredictableAuditQPolicy::ExternallySuppliedPrelabelSchedule,
            maximum_expected_selection_numerator: None,
            q_policy_id: "risk-stratum-policy".to_owned(),
            q_policy_version: "1".to_owned(),
        }
    }

    fn event(index: usize, q_numerator: u128, random_word: u64) -> PredictableAuditEvent {
        PredictableAuditEvent {
            sequence_number: index,
            record_id: format!("event-{index}"),
            prelabel_history_sha256: digest('c'),
            inclusion_probability: DyadicInclusionProbability {
                numerator: q_numerator,
            },
            prelabel_priority_score_numerator: 0,
            random_word,
        }
    }

    #[test]
    fn dyadic_probability_is_exact_and_covers_certainty() {
        let half = DyadicInclusionProbability {
            numerator: 1_u128 << 63,
        };
        assert_eq!(half.as_f64(), 0.5);
        assert!(!half.selects(1_u64 << 63));
        assert!(half.selects((1_u64 << 63) - 1));

        let certain = DyadicInclusionProbability {
            numerator: DYADIC_DENOMINATOR,
        };
        assert_eq!(certain.as_f64(), 1.0);
        assert!(certain.selects(u64::MAX));
    }

    #[test]
    fn selection_uses_eventwise_predictable_q_and_external_random_words() {
        let events = vec![
            event(0, 1_u128 << 63, 0),
            event(1, 3_u128 << 62, u64::MAX),
            event(2, DYADIC_DENOMINATOR, u64::MAX),
        ];
        let receipt = build_predictable_audit_receipt(&events, &design()).unwrap();
        assert_eq!(receipt.population_size, 3);
        assert_eq!(receipt.selected_count, 2);
        assert!(receipt.selections[0].selected_for_adjudication);
        assert!(!receipt.selections[1].selected_for_adjudication);
        assert!(receipt.selections[2].selected_for_adjudication);
        assert_eq!(receipt.selections[1].inclusion_probability(), 0.75);
    }

    #[test]
    fn exact_dyadic_grid_rejects_unrepresentable_probabilities() {
        for numerator in [0, 1, (1_u128 << 63) + 1, DYADIC_DENOMINATOR + 1] {
            assert!(matches!(
                DyadicInclusionProbability { numerator }.validate(),
                Err(PredictableAuditError::InvalidProbabilityNumerator(_))
            ));
        }
    }

    #[test]
    fn zero_or_below_floor_probability_fails_closed() {
        let events = vec![event(0, 1_u128 << 62, 0)];
        assert_eq!(
            build_predictable_audit_receipt(&events, &design()).unwrap_err(),
            PredictableAuditError::ProbabilityBelowMinimum { sequence_number: 0 }
        );
    }

    #[test]
    fn q_min_is_positive_and_on_the_exact_dyadic_grid() {
        for numerator in [0, 1, (1_u128 << 62) + 1, DYADIC_DENOMINATOR + 1] {
            let invalid = PredictableAuditDesign {
                minimum_inclusion_probability: DyadicInclusionProbability { numerator },
                ..design()
            };
            assert!(matches!(
                build_predictable_audit_receipt(&[event(0, 1_u128 << 63, 0)], &invalid),
                Err(PredictableAuditError::InvalidProbabilityNumerator(_))
            ));
        }
    }

    #[test]
    fn history_and_manifest_digests_are_validated() {
        let mut invalid_event = event(0, 1_u128 << 63, 0);
        invalid_event.prelabel_history_sha256 = "no-digest".to_owned();
        assert!(matches!(
            build_predictable_audit_receipt(&[invalid_event], &design()),
            Err(PredictableAuditError::InvalidPrelabelHistoryDigest { .. })
        ));

        let mut invalid_design = design();
        invalid_design.random_stream_manifest_sha256 = "not-a-digest".to_owned();
        assert_eq!(
            build_predictable_audit_receipt(&[event(0, 1_u128 << 63, 0)], &invalid_design)
                .unwrap_err(),
            PredictableAuditError::InvalidRandomStreamManifestDigest
        );
    }

    #[test]
    fn event_sequence_and_record_identity_are_exact() {
        let bad_sequence = event(1, 1_u128 << 63, 0);
        assert_eq!(
            build_predictable_audit_receipt(std::slice::from_ref(&bad_sequence), &design())
                .unwrap_err(),
            PredictableAuditError::NonSequentialIndex {
                expected: 0,
                actual: 1,
            }
        );
        let duplicate = vec![
            event(0, 1_u128 << 63, 0),
            PredictableAuditEvent {
                sequence_number: 1,
                record_id: "event-0".to_owned(),
                ..event(1, 1_u128 << 63, 0)
            },
        ];
        assert!(matches!(
            build_predictable_audit_receipt(&duplicate, &design()),
            Err(PredictableAuditError::DuplicateRecordId(_))
        ));
    }

    #[test]
    fn predictable_expected_audit_budget_is_exact_and_fails_closed() {
        let events = vec![
            event(0, 1_u128 << 63, 0),
            event(1, 3_u128 << 62, u64::MAX),
            event(2, DYADIC_DENOMINATOR, u64::MAX),
        ];
        let exact_budget = (1_u128 << 63) + (3_u128 << 62) + DYADIC_DENOMINATOR;
        let within_budget = PredictableAuditDesign {
            maximum_expected_selection_numerator: Some(exact_budget),
            ..design()
        };
        let receipt = build_predictable_audit_receipt(&events, &within_budget).unwrap();
        assert_eq!(
            receipt.predictable_expected_selection_numerator,
            exact_budget
        );
        assert_eq!(receipt.predictable_expected_selected_count, 2.25);

        let too_small = PredictableAuditDesign {
            maximum_expected_selection_numerator: Some(exact_budget - 1),
            ..design()
        };
        assert_eq!(
            build_predictable_audit_receipt(&events, &too_small).unwrap_err(),
            PredictableAuditError::ExpectedAuditBudgetExceeded {
                expected_numerator: exact_budget,
                maximum_numerator: exact_budget - 1,
            }
        );
    }

    #[test]
    fn linear_prelabel_priority_maps_to_exact_monotone_q_values() {
        let policy = PredictableAuditQPolicy::LinearPrelabelPriority {
            minimum: DyadicInclusionProbability {
                numerator: 1_u128 << 62,
            },
            maximum: DyadicInclusionProbability {
                numerator: DYADIC_DENOMINATOR,
            },
        };
        let scores = [0_u64, 1_u64 << 51, 1_u64 << 52, 3_u64 << 51, 1_u64 << 53];
        let q_values = scores
            .iter()
            .map(|score| policy.inclusion_probability(*score).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(
            q_values.iter().map(|q| q.as_f64()).collect::<Vec<_>>(),
            vec![0.25, 0.4375, 0.625, 0.8125, 1.0]
        );
        assert!(
            q_values
                .windows(2)
                .all(|pair| { pair[0].numerator <= pair[1].numerator })
        );
    }

    #[test]
    fn linear_prelabel_priority_policy_is_checked_for_each_event() {
        let q_policy = PredictableAuditQPolicy::LinearPrelabelPriority {
            minimum: DyadicInclusionProbability {
                numerator: 1_u128 << 62,
            },
            maximum: DyadicInclusionProbability {
                numerator: DYADIC_DENOMINATOR,
            },
        };
        let adaptive_design = PredictableAuditDesign {
            minimum_inclusion_probability: DyadicInclusionProbability {
                numerator: 1_u128 << 62,
            },
            q_policy,
            ..design()
        };
        let mut first = event(0, 1_u128 << 62, 0);
        first.prelabel_priority_score_numerator = 0;
        let mut second = event(1, 5_u128 << 61, 0);
        second.prelabel_priority_score_numerator = 1_u64 << 52;
        let mut third = event(2, DYADIC_DENOMINATOR, u64::MAX);
        third.prelabel_priority_score_numerator = 1_u64 << 53;
        let receipt = build_predictable_audit_receipt(
            &[first.clone(), second.clone(), third],
            &adaptive_design,
        )
        .unwrap();
        assert_eq!(
            receipt
                .selections
                .iter()
                .map(PredictableAuditSelection::inclusion_probability)
                .collect::<Vec<_>>(),
            vec![0.25, 0.625, 1.0]
        );
        assert_eq!(
            receipt
                .selections
                .iter()
                .map(|selection| selection.prelabel_priority_score_numerator)
                .collect::<Vec<_>>(),
            vec![0, 1_u64 << 52, 1_u64 << 53]
        );

        second.inclusion_probability = DyadicInclusionProbability {
            numerator: 3_u128 << 62,
        };
        assert_eq!(
            build_predictable_audit_receipt(&[first, second], &adaptive_design).unwrap_err(),
            PredictableAuditError::QPolicyMismatch { sequence_number: 1 }
        );
    }

    #[test]
    fn linear_prelabel_priority_rejects_invalid_score_and_range() {
        let bad_score_policy = PredictableAuditQPolicy::LinearPrelabelPriority {
            minimum: DyadicInclusionProbability {
                numerator: 1_u128 << 62,
            },
            maximum: DyadicInclusionProbability {
                numerator: DYADIC_DENOMINATOR,
            },
        };
        assert_eq!(
            bad_score_policy
                .inclusion_probability((1_u64 << 53) + 1)
                .unwrap_err(),
            PredictableAuditError::InvalidPriorityScore((1_u64 << 53) + 1)
        );

        let bad_range = PredictableAuditQPolicy::LinearPrelabelPriority {
            minimum: DyadicInclusionProbability {
                numerator: 1_u128 << 63,
            },
            maximum: DyadicInclusionProbability {
                numerator: 1_u128 << 62,
            },
        };
        assert_eq!(
            bad_range.inclusion_probability(0).unwrap_err(),
            PredictableAuditError::InvalidQPolicyRange
        );
    }

    #[test]
    fn output_receipt_does_not_expose_raw_random_words() {
        let receipt =
            build_predictable_audit_receipt(&[event(0, 1_u128 << 63, 123456789)], &design())
                .unwrap();
        let serialized = serde_json::to_value(receipt).unwrap();
        assert_eq!(
            serialized["selections"][0]["inclusion_probability_denominator"],
            "18446744073709551616"
        );
        assert_eq!(
            serialized["predictable_expected_selection_numerator"].as_str(),
            Some("9223372036854775808")
        );
        assert!(serialized["selections"][0].get("random_word").is_none());
        assert!(
            serialized["selections"][0]
                .get("selected_for_adjudication")
                .is_some()
        );
        assert!(
            serialized["selections"][0]
                .get("prelabel_history_sha256")
                .is_some()
        );
    }

    #[test]
    fn custodian_receipt_adapts_to_sowrc_only_with_complete_selected_labels() {
        let receipt = build_predictable_audit_receipt(
            &[
                event(0, 1_u128 << 63, 0),
                event(1, 1_u128 << 63, u64::MAX),
                event(2, DYADIC_DENOMINATOR, u64::MAX),
            ],
            &design(),
        )
        .unwrap();
        // Events 0 and 2 are selected by the external random words.
        let labels = BTreeMap::from([("event-0".to_owned(), 0.1), ("event-2".to_owned(), 0.9)]);
        let observations = receipt.to_sowrc_observations(&labels).unwrap();
        assert_eq!(observations.len(), 3);
        assert_eq!(observations[0].inclusion_probability, 0.5);
        assert_eq!(observations[0].true_label_nonconformity, Some(0.1));
        assert!(!observations[1].label_observed);
        assert_eq!(observations[1].true_label_nonconformity, None);
        assert_eq!(observations[2].inclusion_probability, 1.0);
        assert_eq!(observations[2].true_label_nonconformity, Some(0.9));
    }

    #[test]
    fn sowrc_adapter_fails_closed_on_missing_extra_or_invalid_audit_labels() {
        let receipt = build_predictable_audit_receipt(
            &[
                event(0, 1_u128 << 63, 0),
                event(1, 1_u128 << 63, u64::MAX),
                event(2, 1_u128 << 63, 0),
            ],
            &design(),
        )
        .unwrap();

        let missing = BTreeMap::from([("event-0".to_owned(), 0.2)]);
        assert_eq!(
            receipt.to_sowrc_observations(&missing).unwrap_err(),
            PredictableAuditError::MissingSelectedAdjudication("event-2".to_owned())
        );

        let nonselected =
            BTreeMap::from([("event-0".to_owned(), 0.2), ("event-1".to_owned(), 0.3)]);
        assert_eq!(
            receipt.to_sowrc_observations(&nonselected).unwrap_err(),
            PredictableAuditError::NonSelectedRecordAdjudicated("event-1".to_owned())
        );

        let unknown = BTreeMap::from([("event-0".to_owned(), 0.2), ("stranger".to_owned(), 0.3)]);
        assert_eq!(
            receipt.to_sowrc_observations(&unknown).unwrap_err(),
            PredictableAuditError::UnknownAdjudicationRecord("stranger".to_owned())
        );

        let invalid = BTreeMap::from([
            ("event-0".to_owned(), f64::NAN),
            ("event-2".to_owned(), 0.3),
        ]);
        assert_eq!(
            receipt.to_sowrc_observations(&invalid).unwrap_err(),
            PredictableAuditError::InvalidNonconformityScore("event-0".to_owned())
        );
    }

    #[test]
    fn q_can_adapt_across_events_without_using_current_outcomes() {
        // The caller supplies q_t as a function of the prior public history
        // digest. The audit event type contains no current outcome field.
        let events = vec![
            event(0, 1_u128 << 63, 0),
            event(1, 3_u128 << 62, 0),
            event(2, 1_u128 << 62, 0),
        ];
        let low_floor_design = PredictableAuditDesign {
            minimum_inclusion_probability: DyadicInclusionProbability {
                numerator: 1_u128 << 62,
            },
            ..design()
        };
        let receipt = build_predictable_audit_receipt(&events, &low_floor_design).unwrap();
        assert_eq!(
            receipt
                .selections
                .iter()
                .map(PredictableAuditSelection::inclusion_probability)
                .collect::<Vec<_>>(),
            vec![0.5, 0.75, 0.25]
        );
    }
}
