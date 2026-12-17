// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Context-bound temporal interaction-network snapshots and conservative deltas.
//!
//! This module does not simulate ecological dynamics or infer ecological
//! absence. It validates typed snapshots and compares only snapshots whose
//! site, context, network semantics, evidence layer, taxonomy, protocol,
//! effort, coverage and assessed-dyad universe are compatible.
//!
//! JSON decoding is deliberately outside this pure-std module. The companion
//! Draft 2020-12 schema defines the wire representation; callers should
//! validate decoded documents against that schema before constructing these
//! types. This module performs the semantic checks that JSON Schema cannot
//! express, including reference integrity and duplicate-edge rejection.

use std::collections::{BTreeMap, BTreeSet};

pub const TEMPORAL_NETWORK_SCHEMA_VERSION: &str = "1.0.0";
const FRACTION_TOLERANCE: f64 = 1.0e-9;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvidenceClass {
    Observed,
    Inferred,
    Simulated,
    Forecast,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NetworkType {
    Potential,
    Realized,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Directionality {
    Directed,
    Undirected,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaxonomicRank {
    Species,
    Genus,
    Family,
    Order,
    Class,
    Phylum,
    Kingdom,
    FunctionalGroup,
    Unresolved,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeIntervalUnit {
    Minute,
    Hour,
    Day,
    Week,
    Month,
    Year,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaxonObservationStatus {
    Detected,
    NotDetected,
    NotSampled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeAssessmentStatus {
    ObservedPresent,
    ObservedNotDetected,
    InferredPresent,
    SimulatedPresent,
    ForecastPresent,
}

impl EdgeAssessmentStatus {
    fn is_positive(self) -> bool {
        matches!(
            self,
            Self::ObservedPresent
                | Self::InferredPresent
                | Self::SimulatedPresent
                | Self::ForecastPresent
        )
    }

    fn belongs_to(self, evidence: EvidenceClass) -> bool {
        matches!(
            (self, evidence),
            (Self::ObservedPresent | Self::ObservedNotDetected, EvidenceClass::Observed)
                | (Self::InferredPresent, EvidenceClass::Inferred)
                | (Self::SimulatedPresent, EvidenceClass::Simulated)
                | (Self::ForecastPresent, EvidenceClass::Forecast)
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectionProbabilityStatus {
    Estimated,
    Unknown,
    NotApplicable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceKind {
    SyntheticFixture,
    ObservationalDataset,
    FieldRecord,
    ModelOutput,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrengthNormalization {
    Raw,
    PerUnitEffort,
    PerIndividual,
    PerResourceUnit,
    Standardized,
    Other,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TimeWindow {
    pub start_utc: String,
    pub end_utc: String,
    pub interval_value: f64,
    pub interval_unit: TimeIntervalUnit,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SiteIdentity {
    pub site_id: String,
    pub boundary_id: String,
    pub spatial_scale: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EcologicalContext {
    pub context_id: String,
    pub habitat: String,
    pub season: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaxonomicResolution {
    pub rank: TaxonomicRank,
    pub authority: String,
    pub version: String,
    pub harmonization_id: Option<String>,
    pub harmonization_digest: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NetworkDescriptor {
    pub network_type: NetworkType,
    pub directionality: Directionality,
    pub interaction_vocabulary: String,
    pub interaction_vocabulary_version: String,
    pub comparison_scope_id: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SamplingEffort {
    pub value: f64,
    pub unit: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SurveyCoverage {
    pub target_taxa_count: usize,
    pub sampled_taxa_count: usize,
    pub detected_taxa_count: usize,
    pub taxon_coverage_fraction: f64,
    pub target_pair_count: usize,
    pub assessed_pair_count: usize,
    pub pair_assessment_fraction: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DetectionDescriptor {
    pub method: String,
    pub probability_status: DetectionProbabilityStatus,
    pub detection_probability: Option<f64>,
    /// v1 intentionally supports only the conservative non-detection policy.
    pub non_detection_is_not_absence: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SurveyProtocol {
    pub protocol_id: String,
    pub protocol_version: String,
    pub method: String,
    pub effort: SamplingEffort,
    pub coverage: SurveyCoverage,
    pub pair_scope_id: String,
    pub detection: DetectionDescriptor,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TaxonObservation {
    pub taxon_id: String,
    pub label: String,
    pub taxonomic_rank: TaxonomicRank,
    pub observation_status: TaxonObservationStatus,
}

#[derive(Debug, Clone, PartialEq)]
pub struct InteractionStrength {
    pub value: f64,
    pub unit: String,
    pub normalization: StrengthNormalization,
    pub method: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EdgeAssessment {
    pub source_taxon_id: String,
    pub target_taxon_id: String,
    pub interaction_type: String,
    pub status: EdgeAssessmentStatus,
    pub strength: Option<InteractionStrength>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Provenance {
    pub source_kind: SourceKind,
    pub source_ref: String,
    pub recorded_at: String,
    pub protocol_version: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TemporalNetworkSnapshot {
    pub schema_version: String,
    pub snapshot_id: String,
    pub time_window: TimeWindow,
    pub site: SiteIdentity,
    pub context: EcologicalContext,
    pub taxonomic_resolution: TaxonomicResolution,
    pub network: NetworkDescriptor,
    pub evidence_class: EvidenceClass,
    pub survey: SurveyProtocol,
    pub taxa: Vec<TaxonObservation>,
    pub edge_assessments: Vec<EdgeAssessment>,
    pub provenance: Provenance,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SnapshotValidationError {
    UnsupportedSchemaVersion,
    EmptyField(&'static str),
    InvalidTimeInterval,
    InvalidTimeWindow,
    InvalidEffort,
    InvalidDetectionProbability,
    DetectionProbabilityStatusMismatch,
    NonDetectionPolicyNotConservative,
    InvalidCoverage(&'static str),
    CoverageCountMismatch(&'static str),
    CoverageFractionMismatch(&'static str),
    TaxonomicRankMismatch { taxon_id: String },
    DuplicateTaxonId { taxon_id: String },
    UnknownTaxonEndpoint { taxon_id: String },
    SelfEdge { taxon_id: String },
    NonCanonicalUndirectedEdge { source: String, target: String },
    DuplicateEdgeKey { source: String, target: String, interaction_type: String },
    EvidenceStatusMismatch { status: EdgeAssessmentStatus, evidence: EvidenceClass },
    NonDetectionHasStrength,
    PositiveEdgeParticipantNotDetected { taxon_id: String },
    NonDetectionParticipantNotSampled { taxon_id: String },
    InvalidStrength(&'static str),
    ProvenanceProtocolMismatch,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IncomparabilityReason {
    SiteMismatch,
    BoundaryMismatch,
    SpatialScaleMismatch,
    ContextMismatch,
    NetworkTypeMismatch,
    DirectionalityMismatch,
    InteractionVocabularyMismatch,
    ComparisonScopeMismatch,
    EvidenceClassMismatch,
    TaxonomicResolutionMismatch,
    TaxonUniverseMismatch,
    TimeIntervalMismatch,
    ProtocolMismatch,
    EffortMismatch,
    DetectionModelMismatch,
    PairScopeMismatch,
    CoverageMismatch,
    AssessedDyadSetMismatch,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ComparisonError {
    InvalidBefore(SnapshotValidationError),
    InvalidAfter(SnapshotValidationError),
    Incomparable(IncomparabilityReason),
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct EdgeKey {
    source: String,
    target: String,
    interaction_type: String,
}

impl EdgeKey {
    fn from_assessment(edge: &EdgeAssessment, directionality: Directionality) -> Self {
        let (source, target) = match directionality {
            Directionality::Directed => (
                edge.source_taxon_id.clone(),
                edge.target_taxon_id.clone(),
            ),
            Directionality::Undirected => {
                if edge.source_taxon_id <= edge.target_taxon_id {
                    (edge.source_taxon_id.clone(), edge.target_taxon_id.clone())
                } else {
                    (edge.target_taxon_id.clone(), edge.source_taxon_id.clone())
                }
            }
        };
        Self {
            source,
            target,
            interaction_type: edge.interaction_type.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaxonDetectionChange {
    pub taxon_id: String,
    pub before: TaxonObservationStatus,
    pub after: TaxonObservationStatus,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TopologyDelta {
    pub assessed_dyad_count: usize,
    pub positive_edges_before: usize,
    pub positive_edges_after: usize,
    pub persistent_positive_edges: usize,
    /// A transition from not-detected to positive in the later snapshot.
    /// It is not, by itself, evidence of colonization.
    pub positive_detection_gains: usize,
    /// A transition from positive to not-detected in the later snapshot.
    /// It is not, by itself, evidence of extinction or permanent link loss.
    pub positive_detection_losses: usize,
    pub not_detected_in_both: usize,
    /// None when the union of positive edge sets is empty.
    pub jaccard_similarity: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrengthUnknownReason {
    NoPersistentPositiveEdges,
    MissingMeasurement,
    IncompatibleUnit,
    IncompatibleNormalization,
    IncompatibleMethod,
    IncompatibleInteractionType,
}

#[derive(Debug, Clone, PartialEq)]
pub enum StrengthComparison {
    Comparable {
        edge_count: usize,
        mean_signed_delta: f64,
        mean_absolute_delta: f64,
        interaction_type: String,
        unit: String,
        normalization: StrengthNormalization,
        method: String,
    },
    Unknown {
        reason: StrengthUnknownReason,
        persistent_edge_count: usize,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct TemporalNetworkDelta {
    pub before_snapshot_id: String,
    pub after_snapshot_id: String,
    pub before_source_ref: String,
    pub after_source_ref: String,
    pub protocol_id: String,
    pub protocol_version: String,
    pub evidence_class: EvidenceClass,
    pub network_type: NetworkType,
    pub topology: TopologyDelta,
    pub strength: StrengthComparison,
    pub taxon_detection_changes: Vec<TaxonDetectionChange>,
    pub coverage_before: SurveyCoverage,
    pub coverage_after: SurveyCoverage,
}

fn parse_utc_timestamp(value: &str) -> Option<i64> {
    // Canonical v1 representation: YYYY-MM-DDTHH:MM:SSZ.
    // Fixed-width whole-second timestamps avoid lexical-order traps caused by
    // variable fractional precision and make ordering deterministic.
    let bytes = value.as_bytes();
    if bytes.len() != 20
        || bytes[4] != b'-'
        || bytes[7] != b'-'
        || bytes[10] != b'T'
        || bytes[13] != b':'
        || bytes[16] != b':'
        || bytes[19] != b'Z'
    {
        return None;
    }
    let parse = |range: std::ops::Range<usize>| -> Option<i64> {
        let mut result = 0i64;
        for byte in &bytes[range] {
            if !byte.is_ascii_digit() {
                return None;
            }
            result = result * 10 + i64::from(*byte - b'0');
        }
        Some(result)
    };
    let year = parse(0..4)?;
    let month = parse(5..7)?;
    let day = parse(8..10)?;
    let hour = parse(11..13)?;
    let minute = parse(14..16)?;
    let second = parse(17..19)?;

    if year < 1
        || !(1..=12).contains(&month)
        || !(0..=23).contains(&hour)
        || !(0..=59).contains(&minute)
        || !(0..=59).contains(&second)
    {
        return None;
    }
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let days_in_month = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap => 29,
        2 => 28,
        _ => return None,
    };
    if day < 1 || day > days_in_month {
        return None;
    }

    // Howard Hinnant's civil-date conversion: days since 1970-01-01.
    let adjusted_year = year - if month <= 2 { 1 } else { 0 };
    let era = if adjusted_year >= 0 {
        adjusted_year
    } else {
        adjusted_year - 399
    } / 400;
    let year_of_era = adjusted_year - era * 400;
    let shifted_month = month + if month > 2 { -3 } else { 9 };
    let day_of_year = (153 * shifted_month + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100
        + day_of_year;
    let days_since_epoch = era * 146_097 + day_of_era - 719_468;

    Some(days_since_epoch * 86_400 + hour * 3_600 + minute * 60 + second)
}

/// Validate semantic invariants that cannot be expressed by the wire schema.
pub fn validate_snapshot(
    snapshot: &TemporalNetworkSnapshot,
) -> Result<(), SnapshotValidationError> {
    if snapshot.schema_version != TEMPORAL_NETWORK_SCHEMA_VERSION {
        return Err(SnapshotValidationError::UnsupportedSchemaVersion);
    }

    for (name, value) in [
        ("snapshot_id", snapshot.snapshot_id.as_str()),
        ("time_window.start_utc", snapshot.time_window.start_utc.as_str()),
        ("time_window.end_utc", snapshot.time_window.end_utc.as_str()),
        ("site.site_id", snapshot.site.site_id.as_str()),
        ("site.boundary_id", snapshot.site.boundary_id.as_str()),
        ("site.spatial_scale", snapshot.site.spatial_scale.as_str()),
        ("context.context_id", snapshot.context.context_id.as_str()),
        ("context.habitat", snapshot.context.habitat.as_str()),
        ("context.season", snapshot.context.season.as_str()),
        ("taxonomic_resolution.authority", snapshot.taxonomic_resolution.authority.as_str()),
        ("taxonomic_resolution.version", snapshot.taxonomic_resolution.version.as_str()),
        ("network.interaction_vocabulary", snapshot.network.interaction_vocabulary.as_str()),
        ("network.interaction_vocabulary_version", snapshot.network.interaction_vocabulary_version.as_str()),
        ("network.comparison_scope_id", snapshot.network.comparison_scope_id.as_str()),
        ("survey.protocol_id", snapshot.survey.protocol_id.as_str()),
        ("survey.protocol_version", snapshot.survey.protocol_version.as_str()),
        ("survey.method", snapshot.survey.method.as_str()),
        ("survey.effort.unit", snapshot.survey.effort.unit.as_str()),
        ("survey.pair_scope_id", snapshot.survey.pair_scope_id.as_str()),
        ("survey.detection.method", snapshot.survey.detection.method.as_str()),
        ("provenance.source_ref", snapshot.provenance.source_ref.as_str()),
        ("provenance.recorded_at", snapshot.provenance.recorded_at.as_str()),
    ] {
        if value.trim().is_empty() {
            return Err(SnapshotValidationError::EmptyField(name));
        }
    }

    if !snapshot.time_window.interval_value.is_finite()
        || snapshot.time_window.interval_value <= 0.0
    {
        return Err(SnapshotValidationError::InvalidTimeInterval);
    }
    let start_seconds = parse_utc_timestamp(&snapshot.time_window.start_utc)
        .ok_or(SnapshotValidationError::InvalidTimeWindow)?;
    let end_seconds = parse_utc_timestamp(&snapshot.time_window.end_utc)
        .ok_or(SnapshotValidationError::InvalidTimeWindow)?;
    if start_seconds >= end_seconds {
        return Err(SnapshotValidationError::InvalidTimeWindow);
    }

    let effort = snapshot.survey.effort.value;
    if !effort.is_finite()
        || effort < 0.0
        || (snapshot.evidence_class == EvidenceClass::Observed && effort <= 0.0)
    {
        return Err(SnapshotValidationError::InvalidEffort);
    }

    if !snapshot.survey.detection.non_detection_is_not_absence {
        return Err(SnapshotValidationError::NonDetectionPolicyNotConservative);
    }
    match (
        snapshot.survey.detection.probability_status,
        snapshot.survey.detection.detection_probability,
    ) {
        (DetectionProbabilityStatus::Estimated, Some(p))
            if p.is_finite() && (0.0..=1.0).contains(&p) => {}
        (DetectionProbabilityStatus::Unknown, None)
        | (DetectionProbabilityStatus::NotApplicable, None) => {}
        (DetectionProbabilityStatus::Estimated, _) => {
            return Err(SnapshotValidationError::InvalidDetectionProbability);
        }
        _ => return Err(SnapshotValidationError::DetectionProbabilityStatusMismatch),
    }
    if snapshot.evidence_class == EvidenceClass::Observed
        && snapshot.survey.detection.probability_status
            == DetectionProbabilityStatus::NotApplicable
    {
        return Err(SnapshotValidationError::DetectionProbabilityStatusMismatch);
    }

    let coverage = &snapshot.survey.coverage;
    if coverage.sampled_taxa_count > coverage.target_taxa_count {
        return Err(SnapshotValidationError::InvalidCoverage("sampled_taxa_count"));
    }
    if coverage.detected_taxa_count > coverage.sampled_taxa_count {
        return Err(SnapshotValidationError::InvalidCoverage("detected_taxa_count"));
    }
    if coverage.assessed_pair_count > coverage.target_pair_count {
        return Err(SnapshotValidationError::InvalidCoverage("assessed_pair_count"));
    }
    if !coverage.taxon_coverage_fraction.is_finite()
        || !(0.0..=1.0).contains(&coverage.taxon_coverage_fraction)
        || !coverage.pair_assessment_fraction.is_finite()
        || !(0.0..=1.0).contains(&coverage.pair_assessment_fraction)
    {
        return Err(SnapshotValidationError::InvalidCoverage("fraction"));
    }
    let expected_taxon_fraction = if coverage.target_taxa_count == 0 {
        0.0
    } else {
        coverage.sampled_taxa_count as f64 / coverage.target_taxa_count as f64
    };
    if (coverage.taxon_coverage_fraction - expected_taxon_fraction).abs()
        > FRACTION_TOLERANCE
    {
        return Err(SnapshotValidationError::CoverageFractionMismatch(
            "taxon_coverage_fraction",
        ));
    }

    let mut taxon_ids = BTreeSet::new();
    let mut sampled_taxa_count = 0usize;
    let mut detected_taxa_count = 0usize;
    for taxon in &snapshot.taxa {
        if taxon.taxon_id.trim().is_empty() {
            return Err(SnapshotValidationError::EmptyField("taxa.taxon_id"));
        }
        if taxon.label.trim().is_empty() {
            return Err(SnapshotValidationError::EmptyField("taxa.label"));
        }
        if taxon.taxonomic_rank != snapshot.taxonomic_resolution.rank {
            return Err(SnapshotValidationError::TaxonomicRankMismatch {
                taxon_id: taxon.taxon_id.clone(),
            });
        }
        if !taxon_ids.insert(taxon.taxon_id.clone()) {
            return Err(SnapshotValidationError::DuplicateTaxonId {
                taxon_id: taxon.taxon_id.clone(),
            });
        }
        if taxon.observation_status != TaxonObservationStatus::NotSampled {
            sampled_taxa_count += 1;
        }
        if taxon.observation_status == TaxonObservationStatus::Detected {
            detected_taxa_count += 1;
        }
    }
    if sampled_taxa_count != coverage.sampled_taxa_count {
        return Err(SnapshotValidationError::CoverageCountMismatch(
            "sampled_taxa_count",
        ));
    }
    if detected_taxa_count != coverage.detected_taxa_count {
        return Err(SnapshotValidationError::CoverageCountMismatch(
            "detected_taxa_count",
        ));
    }

    let mut edge_keys = BTreeSet::new();
    for edge in &snapshot.edge_assessments {
        if edge.source_taxon_id.trim().is_empty()
            || edge.target_taxon_id.trim().is_empty()
            || edge.interaction_type.trim().is_empty()
        {
            return Err(SnapshotValidationError::EmptyField("edge_assessments"));
        }
        if edge.source_taxon_id == edge.target_taxon_id {
            return Err(SnapshotValidationError::SelfEdge {
                taxon_id: edge.source_taxon_id.clone(),
            });
        }
        if !taxon_ids.contains(&edge.source_taxon_id) {
            return Err(SnapshotValidationError::UnknownTaxonEndpoint {
                taxon_id: edge.source_taxon_id.clone(),
            });
        }
        if !taxon_ids.contains(&edge.target_taxon_id) {
            return Err(SnapshotValidationError::UnknownTaxonEndpoint {
                taxon_id: edge.target_taxon_id.clone(),
            });
        }
        if snapshot.network.directionality == Directionality::Undirected
            && edge.source_taxon_id > edge.target_taxon_id
        {
            return Err(SnapshotValidationError::NonCanonicalUndirectedEdge {
                source: edge.source_taxon_id.clone(),
                target: edge.target_taxon_id.clone(),
            });
        }
        if !edge.status.belongs_to(snapshot.evidence_class) {
            return Err(SnapshotValidationError::EvidenceStatusMismatch {
                status: edge.status,
                evidence: snapshot.evidence_class,
            });
        }
        if edge.status == EdgeAssessmentStatus::ObservedNotDetected {
            if edge.strength.is_some() {
                return Err(SnapshotValidationError::NonDetectionHasStrength);
            }
            for taxon_id in [&edge.source_taxon_id, &edge.target_taxon_id] {
                let taxon = snapshot
                    .taxa
                    .iter()
                    .find(|candidate| candidate.taxon_id == *taxon_id)
                    .expect("taxon endpoint was checked above");
                if taxon.observation_status == TaxonObservationStatus::NotSampled {
                    return Err(
                        SnapshotValidationError::NonDetectionParticipantNotSampled {
                            taxon_id: taxon_id.clone(),
                        },
                    );
                }
            }
        }
        if edge.status.is_positive() {
            for taxon_id in [&edge.source_taxon_id, &edge.target_taxon_id] {
                let taxon = snapshot
                    .taxa
                    .iter()
                    .find(|candidate| candidate.taxon_id == *taxon_id)
                    .expect("taxon endpoint was checked above");
                if taxon.observation_status != TaxonObservationStatus::Detected
                    && snapshot.evidence_class == EvidenceClass::Observed
                {
                    return Err(
                        SnapshotValidationError::PositiveEdgeParticipantNotDetected {
                            taxon_id: taxon_id.clone(),
                        },
                    );
                }
            }
        }
        if let Some(strength) = &edge.strength {
            if !strength.value.is_finite() || strength.value < 0.0 {
                return Err(SnapshotValidationError::InvalidStrength("value"));
            }
            if strength.unit.trim().is_empty() {
                return Err(SnapshotValidationError::InvalidStrength("unit"));
            }
            if strength.method.trim().is_empty() {
                return Err(SnapshotValidationError::InvalidStrength("method"));
            }
        }
        let key = EdgeKey::from_assessment(edge, snapshot.network.directionality);
        if !edge_keys.insert(key.clone()) {
            return Err(SnapshotValidationError::DuplicateEdgeKey {
                source: key.source,
                target: key.target,
                interaction_type: key.interaction_type,
            });
        }
    }

    if edge_keys.len() != coverage.assessed_pair_count {
        return Err(SnapshotValidationError::CoverageCountMismatch(
            "assessed_pair_count",
        ));
    }
    let expected_pair_fraction = if coverage.target_pair_count == 0 {
        0.0
    } else {
        edge_keys.len() as f64 / coverage.target_pair_count as f64
    };
    if (coverage.pair_assessment_fraction - expected_pair_fraction).abs()
        > FRACTION_TOLERANCE
    {
        return Err(SnapshotValidationError::CoverageFractionMismatch(
            "pair_assessment_fraction",
        ));
    }

    if snapshot.provenance.protocol_version != snapshot.survey.protocol_version {
        return Err(SnapshotValidationError::ProvenanceProtocolMismatch);
    }
    Ok(())
}

fn edge_map<'a>(
    snapshot: &'a TemporalNetworkSnapshot,
) -> BTreeMap<EdgeKey, &'a EdgeAssessment> {
    snapshot
        .edge_assessments
        .iter()
        .map(|edge| {
            (
                EdgeKey::from_assessment(edge, snapshot.network.directionality),
                edge,
            )
        })
        .collect()
}

fn ensure_comparable(
    before: &TemporalNetworkSnapshot,
    after: &TemporalNetworkSnapshot,
) -> Result<(), IncomparabilityReason> {
    if before.site.site_id != after.site.site_id {
        return Err(IncomparabilityReason::SiteMismatch);
    }
    if before.site.boundary_id != after.site.boundary_id {
        return Err(IncomparabilityReason::BoundaryMismatch);
    }
    if before.site.spatial_scale != after.site.spatial_scale {
        return Err(IncomparabilityReason::SpatialScaleMismatch);
    }
    if before.context != after.context {
        return Err(IncomparabilityReason::ContextMismatch);
    }
    if before.network.network_type != after.network.network_type {
        return Err(IncomparabilityReason::NetworkTypeMismatch);
    }
    if before.network.directionality != after.network.directionality {
        return Err(IncomparabilityReason::DirectionalityMismatch);
    }
    if before.network.interaction_vocabulary != after.network.interaction_vocabulary
        || before.network.interaction_vocabulary_version
            != after.network.interaction_vocabulary_version
    {
        return Err(IncomparabilityReason::InteractionVocabularyMismatch);
    }
    if before.network.comparison_scope_id != after.network.comparison_scope_id {
        return Err(IncomparabilityReason::ComparisonScopeMismatch);
    }
    if before.evidence_class != after.evidence_class {
        return Err(IncomparabilityReason::EvidenceClassMismatch);
    }
    if before.taxonomic_resolution != after.taxonomic_resolution {
        return Err(IncomparabilityReason::TaxonomicResolutionMismatch);
    }

    let before_taxa: BTreeSet<&str> = before.taxa.iter().map(|t| t.taxon_id.as_str()).collect();
    let after_taxa: BTreeSet<&str> = after.taxa.iter().map(|t| t.taxon_id.as_str()).collect();
    if before_taxa != after_taxa {
        return Err(IncomparabilityReason::TaxonUniverseMismatch);
    }

    if before.time_window.interval_value != after.time_window.interval_value
        || before.time_window.interval_unit != after.time_window.interval_unit
    {
        return Err(IncomparabilityReason::TimeIntervalMismatch);
    }
    if before.survey.protocol_id != after.survey.protocol_id
        || before.survey.protocol_version != after.survey.protocol_version
        || before.survey.method != after.survey.method
    {
        return Err(IncomparabilityReason::ProtocolMismatch);
    }
    if before.survey.effort != after.survey.effort {
        return Err(IncomparabilityReason::EffortMismatch);
    }
    if before.survey.detection != after.survey.detection {
        return Err(IncomparabilityReason::DetectionModelMismatch);
    }
    if before.survey.pair_scope_id != after.survey.pair_scope_id {
        return Err(IncomparabilityReason::PairScopeMismatch);
    }

    let a = &before.survey.coverage;
    let b = &after.survey.coverage;
    if a.target_taxa_count != b.target_taxa_count
        || a.sampled_taxa_count != b.sampled_taxa_count
        || (a.taxon_coverage_fraction - b.taxon_coverage_fraction).abs()
            > FRACTION_TOLERANCE
        || a.target_pair_count != b.target_pair_count
        || a.assessed_pair_count != b.assessed_pair_count
        || (a.pair_assessment_fraction - b.pair_assessment_fraction).abs()
            > FRACTION_TOLERANCE
    {
        return Err(IncomparabilityReason::CoverageMismatch);
    }

    let before_edges: BTreeSet<EdgeKey> = edge_map(before).into_keys().collect();
    let after_edges: BTreeSet<EdgeKey> = edge_map(after).into_keys().collect();
    if before_edges != after_edges {
        return Err(IncomparabilityReason::AssessedDyadSetMismatch);
    }
    Ok(())
}

/// Compare two snapshots only after both validate and all comparability gates pass.
///
/// Positive-link gains/losses are changes in recorded status within a matched
/// assessment panel. They are never converted into colonization/extinction
/// claims. Strength is reported as Unknown if any persistent link lacks a
/// compatible measurement; this avoids hiding a missingness pattern in an
/// average over only the easiest links.
pub fn compare_snapshots(
    before: &TemporalNetworkSnapshot,
    after: &TemporalNetworkSnapshot,
) -> Result<TemporalNetworkDelta, ComparisonError> {
    validate_snapshot(before).map_err(ComparisonError::InvalidBefore)?;
    validate_snapshot(after).map_err(ComparisonError::InvalidAfter)?;
    ensure_comparable(before, after).map_err(ComparisonError::Incomparable)?;

    let before_map = edge_map(before);
    let after_map = edge_map(after);
    let mut positive_before = BTreeSet::new();
    let mut positive_after = BTreeSet::new();
    let mut persistent = Vec::new();
    let mut gains = 0usize;
    let mut losses = 0usize;
    let mut both_not_detected = 0usize;

    for (key, before_edge) in &before_map {
        let after_edge = after_map
            .get(key)
            .expect("assessed-dyad set equality checked before comparison");
        let before_positive = before_edge.status.is_positive();
        let after_positive = after_edge.status.is_positive();
        if before_positive {
            positive_before.insert(key.clone());
        }
        if after_positive {
            positive_after.insert(key.clone());
        }
        match (before_positive, after_positive) {
            (true, true) => persistent.push((key, *before_edge, *after_edge)),
            (false, true) => gains += 1,
            (true, false) => losses += 1,
            (false, false) => both_not_detected += 1,
        }
    }

    let union_count = positive_before.union(&positive_after).count();
    let jaccard_similarity = if union_count == 0 {
        None
    } else {
        Some(
            positive_before.intersection(&positive_after).count() as f64
                / union_count as f64,
        )
    };

    let strength = summarize_strength(&persistent);
    let before_taxa: BTreeMap<&str, &TaxonObservation> = before
        .taxa
        .iter()
        .map(|taxon| (taxon.taxon_id.as_str(), taxon))
        .collect();
    let after_taxa: BTreeMap<&str, &TaxonObservation> = after
        .taxa
        .iter()
        .map(|taxon| (taxon.taxon_id.as_str(), taxon))
        .collect();
    let mut taxon_detection_changes = Vec::new();
    for (taxon_id, before_taxon) in before_taxa {
        let after_taxon = after_taxa
            .get(taxon_id)
            .expect("taxon universe equality checked before comparison");
        if before_taxon.observation_status != after_taxon.observation_status {
            taxon_detection_changes.push(TaxonDetectionChange {
                taxon_id: taxon_id.to_owned(),
                before: before_taxon.observation_status,
                after: after_taxon.observation_status,
            });
        }
    }

    Ok(TemporalNetworkDelta {
        before_snapshot_id: before.snapshot_id.clone(),
        after_snapshot_id: after.snapshot_id.clone(),
        before_source_ref: before.provenance.source_ref.clone(),
        after_source_ref: after.provenance.source_ref.clone(),
        protocol_id: before.survey.protocol_id.clone(),
        protocol_version: before.survey.protocol_version.clone(),
        evidence_class: before.evidence_class,
        network_type: before.network.network_type,
        topology: TopologyDelta {
            assessed_dyad_count: before_map.len(),
            positive_edges_before: positive_before.len(),
            positive_edges_after: positive_after.len(),
            persistent_positive_edges: persistent.len(),
            positive_detection_gains: gains,
            positive_detection_losses: losses,
            not_detected_in_both: both_not_detected,
            jaccard_similarity,
        },
        strength,
        taxon_detection_changes,
        coverage_before: before.survey.coverage.clone(),
        coverage_after: after.survey.coverage.clone(),
    })
}

fn summarize_strength(
    persistent: &[(&EdgeKey, &EdgeAssessment, &EdgeAssessment)],
) -> StrengthComparison {
    if persistent.is_empty() {
        return StrengthComparison::Unknown {
            reason: StrengthUnknownReason::NoPersistentPositiveEdges,
            persistent_edge_count: 0,
        };
    }

    let mut signed_sum = 0.0;
    let mut absolute_sum = 0.0;
    let mut interaction_type: Option<&str> = None;
    let mut unit: Option<&str> = None;
    let mut normalization: Option<StrengthNormalization> = None;
    let mut method: Option<&str> = None;

    for (_, before_edge, after_edge) in persistent {
        if before_edge.interaction_type != after_edge.interaction_type {
            return StrengthComparison::Unknown {
                reason: StrengthUnknownReason::IncompatibleInteractionType,
                persistent_edge_count: persistent.len(),
            };
        }
        if let Some(expected) = interaction_type {
            if expected != before_edge.interaction_type.as_str() {
                return StrengthComparison::Unknown {
                    reason: StrengthUnknownReason::IncompatibleInteractionType,
                    persistent_edge_count: persistent.len(),
                };
            }
        } else {
            interaction_type = Some(before_edge.interaction_type.as_str());
        }
        let (Some(before), Some(after)) = (&before_edge.strength, &after_edge.strength) else {
            return StrengthComparison::Unknown {
                reason: StrengthUnknownReason::MissingMeasurement,
                persistent_edge_count: persistent.len(),
            };
        };
        if before.unit != after.unit {
            return StrengthComparison::Unknown {
                reason: StrengthUnknownReason::IncompatibleUnit,
                persistent_edge_count: persistent.len(),
            };
        }
        if before.normalization != after.normalization {
            return StrengthComparison::Unknown {
                reason: StrengthUnknownReason::IncompatibleNormalization,
                persistent_edge_count: persistent.len(),
            };
        }
        if before.method != after.method {
            return StrengthComparison::Unknown {
                reason: StrengthUnknownReason::IncompatibleMethod,
                persistent_edge_count: persistent.len(),
            };
        }
        if let Some(expected) = unit {
            if expected != before.unit.as_str() {
                return StrengthComparison::Unknown {
                    reason: StrengthUnknownReason::IncompatibleUnit,
                    persistent_edge_count: persistent.len(),
                };
            }
        } else {
            unit = Some(before.unit.as_str());
        }
        if let Some(expected) = normalization {
            if expected != before.normalization {
                return StrengthComparison::Unknown {
                    reason: StrengthUnknownReason::IncompatibleNormalization,
                    persistent_edge_count: persistent.len(),
                };
            }
        } else {
            normalization = Some(before.normalization);
        }
        if let Some(expected) = method {
            if expected != before.method.as_str() {
                return StrengthComparison::Unknown {
                    reason: StrengthUnknownReason::IncompatibleMethod,
                    persistent_edge_count: persistent.len(),
                };
            }
        } else {
            method = Some(before.method.as_str());
        }

        let delta = after.value - before.value;
        signed_sum += delta;
        absolute_sum += delta.abs();
    }

    let n = persistent.len() as f64;
    StrengthComparison::Comparable {
        edge_count: persistent.len(),
        mean_signed_delta: signed_sum / n,
        mean_absolute_delta: absolute_sum / n,
        interaction_type: interaction_type.unwrap_or_default().to_owned(),
        unit: unit.unwrap_or_default().to_owned(),
        normalization: normalization.unwrap_or(StrengthNormalization::Raw),
        method: method.unwrap_or_default().to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn taxon(id: &str, status: TaxonObservationStatus) -> TaxonObservation {
        TaxonObservation {
            taxon_id: id.to_owned(),
            label: format!("{id} synthetic taxon"),
            taxonomic_rank: TaxonomicRank::Species,
            observation_status: status,
        }
    }

    fn positive_edge(source: &str, target: &str, value: Option<f64>) -> EdgeAssessment {
        EdgeAssessment {
            source_taxon_id: source.to_owned(),
            target_taxon_id: target.to_owned(),
            interaction_type: "pollination".to_owned(),
            status: EdgeAssessmentStatus::ObservedPresent,
            strength: value.map(|value| InteractionStrength {
                value,
                unit: "visits_per_flower_hour".to_owned(),
                normalization: StrengthNormalization::PerUnitEffort,
                method: "visual-count-v1".to_owned(),
            }),
        }
    }

    fn non_detection_edge(source: &str, target: &str) -> EdgeAssessment {
        EdgeAssessment {
            source_taxon_id: source.to_owned(),
            target_taxon_id: target.to_owned(),
            interaction_type: "pollination".to_owned(),
            status: EdgeAssessmentStatus::ObservedNotDetected,
            strength: None,
        }
    }

    fn snapshot() -> TemporalNetworkSnapshot {
        TemporalNetworkSnapshot {
            schema_version: TEMPORAL_NETWORK_SCHEMA_VERSION.to_owned(),
            snapshot_id: "snapshot-t0".to_owned(),
            time_window: TimeWindow {
                start_utc: "2026-10-01T00:00:00Z".to_owned(),
                end_utc: "2026-10-31T00:00:00Z".to_owned(),
                interval_value: 30.0,
                interval_unit: TimeIntervalUnit::Day,
            },
            site: SiteIdentity {
                site_id: "site-1".to_owned(),
                boundary_id: "block-1".to_owned(),
                spatial_scale: "orchard_block".to_owned(),
            },
            context: EcologicalContext {
                context_id: "orchard-spring".to_owned(),
                habitat: "orchard".to_owned(),
                season: "spring".to_owned(),
            },
            taxonomic_resolution: TaxonomicResolution {
                rank: TaxonomicRank::Species,
                authority: "test-taxonomy".to_owned(),
                version: "1".to_owned(),
                harmonization_id: None,
                harmonization_digest: None,
            },
            network: NetworkDescriptor {
                network_type: NetworkType::Realized,
                directionality: Directionality::Directed,
                interaction_vocabulary: "rel-eco".to_owned(),
                interaction_vocabulary_version: "1".to_owned(),
                comparison_scope_id: "pollination-panel".to_owned(),
            },
            evidence_class: EvidenceClass::Observed,
            survey: SurveyProtocol {
                protocol_id: "visual-survey".to_owned(),
                protocol_version: "1".to_owned(),
                method: "standardized flower observation".to_owned(),
                effort: SamplingEffort {
                    value: 10.0,
                    unit: "observer_hour".to_owned(),
                },
                coverage: SurveyCoverage {
                    target_taxa_count: 3,
                    sampled_taxa_count: 3,
                    detected_taxa_count: 3,
                    taxon_coverage_fraction: 1.0,
                    target_pair_count: 2,
                    assessed_pair_count: 2,
                    pair_assessment_fraction: 1.0,
                },
                pair_scope_id: "dyad-panel".to_owned(),
                detection: DetectionDescriptor {
                    method: "repeat-visit".to_owned(),
                    probability_status: DetectionProbabilityStatus::Estimated,
                    detection_probability: Some(0.8),
                    non_detection_is_not_absence: true,
                },
            },
            taxa: vec![
                taxon("pollinator-a", TaxonObservationStatus::Detected),
                taxon("pollinator-b", TaxonObservationStatus::Detected),
                taxon("crop-a", TaxonObservationStatus::Detected),
            ],
            edge_assessments: vec![
                positive_edge("pollinator-a", "crop-a", Some(0.8)),
                non_detection_edge("pollinator-b", "crop-a"),
            ],
            provenance: Provenance {
                source_kind: SourceKind::SyntheticFixture,
                source_ref: "synthetic:test/snapshot-t0".to_owned(),
                recorded_at: "2026-12-17T00:00:00Z".to_owned(),
                protocol_version: "1".to_owned(),
            },
        }
    }

    #[test]
    fn reversed_or_non_utc_time_window_is_rejected() {
        let mut invalid = snapshot();
        invalid.time_window.start_utc = "2026-11-01T00:00:00Z".to_owned();
        invalid.time_window.end_utc = "2026-10-01T00:00:00Z".to_owned();
        assert_eq!(
            validate_snapshot(&invalid),
            Err(SnapshotValidationError::InvalidTimeWindow)
        );

        invalid.time_window.start_utc = "2026-10-01T00:00:00+02:00".to_owned();
        invalid.time_window.end_utc = "2026-10-02T00:00:00+02:00".to_owned();
        assert_eq!(
            validate_snapshot(&invalid),
            Err(SnapshotValidationError::InvalidTimeWindow)
        );
    }

    #[test]
    fn utc_timestamp_parser_accepts_leap_day_and_rejects_invalid_dates() {
        let mut valid = snapshot();
        valid.time_window.start_utc = "2024-02-29T23:59:59Z".to_owned();
        valid.time_window.end_utc = "2024-03-01T00:00:00Z".to_owned();
        assert!(validate_snapshot(&valid).is_ok());

        valid.time_window.start_utc = "2026-02-29T00:00:00Z".to_owned();
        assert_eq!(
            validate_snapshot(&valid),
            Err(SnapshotValidationError::InvalidTimeWindow)
        );

        valid.time_window.start_utc = "0000-01-01T00:00:00Z".to_owned();
        assert_eq!(
            validate_snapshot(&valid),
            Err(SnapshotValidationError::InvalidTimeWindow)
        );
    }

    #[test]
    fn stable_topology_has_jaccard_one() {
        let before = snapshot();
        let mut after = snapshot();
        after.snapshot_id = "snapshot-t1".to_owned();
        after.time_window.start_utc = "2026-11-01T00:00:00Z".to_owned();
        let delta = compare_snapshots(&before, &after).unwrap();
        assert_eq!(delta.topology.jaccard_similarity, Some(1.0));
        assert_eq!(delta.topology.persistent_positive_edges, 1);
        assert_eq!(delta.topology.positive_detection_gains, 0);
        assert_eq!(delta.topology.positive_detection_losses, 0);
    }

    #[test]
    fn strength_rewiring_does_not_change_topology() {
        let before = snapshot();
        let mut after = snapshot();
        after.edge_assessments[0].strength.as_mut().unwrap().value = 1.1;
        let delta = compare_snapshots(&before, &after).unwrap();
        assert_eq!(delta.topology.jaccard_similarity, Some(1.0));
        match delta.strength {
            StrengthComparison::Comparable {
                mean_signed_delta, ..
            } => assert!((mean_signed_delta - 0.3).abs() < 1e-12),
            other => panic!("expected comparable strength, got {other:?}"),
        }
    }

    #[test]
    fn newly_detected_link_is_a_status_gain_not_colonization() {
        let before = snapshot();
        let mut after = snapshot();
        after.edge_assessments[1].status = EdgeAssessmentStatus::ObservedPresent;
        after.edge_assessments[1].strength = Some(InteractionStrength {
            value: 0.2,
            unit: "visits_per_flower_hour".to_owned(),
            normalization: StrengthNormalization::PerUnitEffort,
            method: "visual-count-v1".to_owned(),
        });
        let delta = compare_snapshots(&before, &after).unwrap();
        assert_eq!(delta.topology.positive_detection_gains, 1);
        assert_eq!(delta.topology.persistent_positive_edges, 1);
        assert_eq!(delta.topology.jaccard_similarity, Some(0.5));
    }

    #[test]
    fn lower_effort_is_incomparable() {
        let before = snapshot();
        let mut after = snapshot();
        after.survey.effort.value = 5.0;
        assert_eq!(
            compare_snapshots(&before, &after),
            Err(ComparisonError::Incomparable(
                IncomparabilityReason::EffortMismatch
            ))
        );
    }

    #[test]
    fn evidence_layers_are_not_mixed() {
        let before = snapshot();
        let mut after = snapshot();
        after.evidence_class = EvidenceClass::Inferred;
        after.edge_assessments[0].status = EdgeAssessmentStatus::InferredPresent;
        after.edge_assessments[1].status = EdgeAssessmentStatus::InferredPresent;
        after.edge_assessments[1].strength = None;
        after.survey.effort.value = 0.0;
        after.survey.detection.probability_status = DetectionProbabilityStatus::NotApplicable;
        after.survey.detection.detection_probability = None;
        assert_eq!(
            compare_snapshots(&before, &after),
            Err(ComparisonError::Incomparable(
                IncomparabilityReason::EvidenceClassMismatch
            ))
        );
    }

    #[test]
    fn isolated_taxon_detection_does_not_invent_an_edge() {
        let before = snapshot();
        let mut after = snapshot();
        after.taxa.push(taxon("isolated", TaxonObservationStatus::Detected));
        after.survey.coverage.target_taxa_count = 4;
        after.survey.coverage.sampled_taxa_count = 4;
        after.survey.coverage.detected_taxa_count = 4;
        after.survey.coverage.taxon_coverage_fraction = 1.0;
        // The target universe changed, so v1.0 correctly refuses comparison.
        assert_eq!(
            compare_snapshots(&before, &after),
            Err(ComparisonError::Incomparable(
                IncomparabilityReason::TaxonUniverseMismatch
            ))
        );
    }

    #[test]
    fn isolated_taxon_in_a_fixed_target_universe_is_reported_separately() {
        let mut before = snapshot();
        before.taxa.push(taxon("pollinator-c", TaxonObservationStatus::NotDetected));
        before.survey.coverage.target_taxa_count = 4;
        before.survey.coverage.sampled_taxa_count = 4;
        before.survey.coverage.detected_taxa_count = 3;
        before.survey.coverage.taxon_coverage_fraction = 1.0;
        let mut after = before.clone();
        after.snapshot_id = "snapshot-t1".to_owned();
        after.taxa[3].observation_status = TaxonObservationStatus::Detected;
        after.survey.coverage.detected_taxa_count = 4;
        let delta = compare_snapshots(&before, &after).unwrap();
        assert_eq!(delta.topology.jaccard_similarity, Some(1.0));
        assert_eq!(delta.topology.positive_detection_gains, 0);
        assert_eq!(delta.taxon_detection_changes.len(), 1);
        assert_eq!(
            delta.taxon_detection_changes[0].after,
            TaxonObservationStatus::Detected
        );
    }

    #[test]
    fn empty_positive_edge_union_has_unknown_jaccard() {
        let mut before = snapshot();
        for edge in &mut before.edge_assessments {
            edge.status = EdgeAssessmentStatus::ObservedNotDetected;
            edge.strength = None;
        }
        let after = before.clone();
        let delta = compare_snapshots(&before, &after).unwrap();
        assert_eq!(delta.topology.jaccard_similarity, None);
        assert_eq!(delta.topology.not_detected_in_both, 2);
    }

    #[test]
    fn missing_strength_does_not_block_topology() {
        let before = snapshot();
        let mut after = snapshot();
        after.edge_assessments[0].strength = None;
        let delta = compare_snapshots(&before, &after).unwrap();
        assert_eq!(delta.topology.jaccard_similarity, Some(1.0));
        assert_eq!(
            delta.strength,
            StrengthComparison::Unknown {
                reason: StrengthUnknownReason::MissingMeasurement,
                persistent_edge_count: 1
            }
        );
    }

    #[test]
    fn strength_is_not_averaged_across_interaction_types() {
        let mut before = snapshot();
        before.edge_assessments[1].status = EdgeAssessmentStatus::ObservedPresent;
        before.edge_assessments[1].interaction_type = "predation".to_owned();
        before.edge_assessments[0].strength.as_mut().unwrap().unit =
            "events_per_hour".to_owned();
        before.edge_assessments[0].strength.as_mut().unwrap().method =
            "observation-v1".to_owned();
        before.edge_assessments[1].strength = Some(InteractionStrength {
            value: 0.2,
            unit: "events_per_hour".to_owned(),
            normalization: StrengthNormalization::PerUnitEffort,
            method: "observation-v1".to_owned(),
        });

        let mut after = before.clone();
        after.snapshot_id = "snapshot-t1".to_owned();
        after.edge_assessments[0].strength.as_mut().unwrap().value = 1.0;
        after.edge_assessments[1].strength.as_mut().unwrap().value = 0.3;

        let delta = compare_snapshots(&before, &after).unwrap();
        assert_eq!(delta.topology.jaccard_similarity, Some(1.0));
        assert_eq!(
            delta.strength,
            StrengthComparison::Unknown {
                reason: StrengthUnknownReason::IncompatibleInteractionType,
                persistent_edge_count: 2
            }
        );
    }

    #[test]
    fn incompatible_strength_units_leave_topology_valid_but_strength_unknown() {
        let before = snapshot();
        let mut after = snapshot();
        after.edge_assessments[0]
            .strength
            .as_mut()
            .unwrap()
            .unit = "grams_per_observer_hour".to_owned();
        let delta = compare_snapshots(&before, &after).unwrap();
        assert_eq!(delta.topology.jaccard_similarity, Some(1.0));
        assert_eq!(
            delta.strength,
            StrengthComparison::Unknown {
                reason: StrengthUnknownReason::IncompatibleUnit,
                persistent_edge_count: 1
            }
        );
    }

    #[test]
    fn undirected_edges_must_use_canonical_endpoint_order() {
        let mut invalid = snapshot();
        invalid.network.directionality = Directionality::Undirected;
        assert!(matches!(
            validate_snapshot(&invalid),
            Err(SnapshotValidationError::NonCanonicalUndirectedEdge { .. })
        ));
    }

    #[test]
    fn omitted_dyad_is_not_silently_converted_to_non_detection() {
        let before = snapshot();
        let mut after = snapshot();
        after.edge_assessments.pop();
        after.survey.coverage.assessed_pair_count = 1;
        after.survey.coverage.pair_assessment_fraction = 0.5;
        assert_eq!(
            compare_snapshots(&before, &after),
            Err(ComparisonError::Incomparable(
                IncomparabilityReason::CoverageMismatch
            ))
        );
    }

    #[test]
    fn duplicate_edge_key_is_rejected() {
        let mut invalid = snapshot();
        invalid.edge_assessments.push(invalid.edge_assessments[0].clone());
        invalid.survey.coverage.assessed_pair_count = 2;
        assert!(matches!(
            validate_snapshot(&invalid),
            Err(SnapshotValidationError::DuplicateEdgeKey { .. })
        ));
    }

    #[test]
    fn self_edge_is_rejected() {
        let mut invalid = snapshot();
        invalid.edge_assessments.push(positive_edge(
            "pollinator-a",
            "pollinator-a",
            Some(0.1),
        ));
        invalid.survey.coverage.target_pair_count = 3;
        invalid.survey.coverage.assessed_pair_count = 3;
        invalid.survey.coverage.pair_assessment_fraction = 1.0;
        assert!(matches!(
            validate_snapshot(&invalid),
            Err(SnapshotValidationError::SelfEdge { .. })
        ));
    }

    #[test]
    fn non_detection_requires_both_participants_to_have_been_sampled() {
        let mut invalid = snapshot();
        invalid.taxa[1].observation_status = TaxonObservationStatus::NotSampled;
        invalid.survey.coverage.sampled_taxa_count = 2;
        invalid.survey.coverage.taxon_coverage_fraction = 2.0 / 3.0;
        assert!(matches!(
            validate_snapshot(&invalid),
            Err(SnapshotValidationError::NonDetectionParticipantNotSampled { .. })
        ));
    }

    #[test]
    fn observed_survey_cannot_mark_detection_process_not_applicable() {
        let mut invalid = snapshot();
        invalid.survey.detection.probability_status = DetectionProbabilityStatus::NotApplicable;
        invalid.survey.detection.detection_probability = None;
        assert_eq!(
            validate_snapshot(&invalid),
            Err(SnapshotValidationError::DetectionProbabilityStatusMismatch)
        );
    }

    #[test]
    fn observed_positive_edge_requires_detected_participants() {
        let mut invalid = snapshot();
        invalid.taxa[0].observation_status = TaxonObservationStatus::NotDetected;
        invalid.survey.coverage.detected_taxa_count = 2;
        assert!(matches!(
            validate_snapshot(&invalid),
            Err(SnapshotValidationError::PositiveEdgeParticipantNotDetected { .. })
        ));
    }

    #[test]
    fn provenance_must_bind_the_survey_protocol_version() {
        let mut invalid = snapshot();
        invalid.provenance.protocol_version = "different-version".to_owned();
        assert_eq!(
            validate_snapshot(&invalid),
            Err(SnapshotValidationError::ProvenanceProtocolMismatch)
        );
    }
}
