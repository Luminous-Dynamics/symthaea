//! Evidence-linked memory records layered over canonical communication types.
//!
//! This module wraps existing communication objects with memory lifecycle
//! metadata. It does not create a competing observation or hypothesis schema.
//! Records are immutable values; lifecycle changes are separate append-only
//! events. Persistence adapters and SQLite migrations are intentionally separate.

use std::collections::HashSet;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use symthaea_communication::{MeaningHypothesis, Provenance, SignalObservation};
use thiserror::Error;

/// Current serialized schema version.
pub const MEMORY_RECORD_SCHEMA_VERSION: u32 = 1;
/// Current serialized schema version for lifecycle events.
pub const MEMORY_LIFECYCLE_SCHEMA_VERSION: u32 = 1;

/// Half-open interval describing when information applies in the world.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidTimeInterval {
    pub valid_from: Option<DateTime<Utc>>,
    pub valid_until: Option<DateTime<Utc>>,
}

impl ValidTimeInterval {
    pub fn validate(&self) -> Result<(), MemoryContractError> {
        if let (Some(start), Some(end)) = (&self.valid_from, &self.valid_until) {
            if start >= end {
                return Err(MemoryContractError::InvalidValidTimeInterval);
            }
        }
        Ok(())
    }
}

/// Existing canonical communication types retained by memory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MemoryRecordPayload {
    Observation(SignalObservation),
    MeaningHypothesis(MeaningHypothesis),
}

impl MemoryRecordPayload {
    fn validate(&self, evidence_ids: &[String]) -> Result<(), MemoryContractError> {
        match self {
            Self::Observation(observation) => observation
                .validate_identity()
                .map_err(|error| MemoryContractError::InvalidObservation(format!("{error:?}"))),
            Self::MeaningHypothesis(hypothesis) => {
                validate_non_empty("hypothesis.id", &hypothesis.id)?;
                if !hypothesis.confidence.is_finite()
                    || !(0.0..=1.0).contains(&hypothesis.confidence)
                {
                    return Err(MemoryContractError::InvalidConfidence);
                }
                validate_references("supporting_evidence", &hypothesis.supporting_evidence)?;
                validate_references("contradicting_evidence", &hypothesis.contradicting_evidence)?;

                let retained: HashSet<&str> = evidence_ids.iter().map(String::as_str).collect();
                for evidence_id in hypothesis
                    .supporting_evidence
                    .iter()
                    .chain(hypothesis.contradicting_evidence.iter())
                {
                    if !retained.contains(evidence_id.as_str()) {
                        return Err(MemoryContractError::UnlinkedEvidence(evidence_id.clone()));
                    }
                }
                Ok(())
            }
        }
    }
}

/// Whether a record is staged or retained; retention is not a truth judgment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum InitialMemoryState {
    Staged,
    Retained,
}

/// Versioned wrapper adding memory lifecycle metadata to communication objects.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvidenceLinkedMemoryRecord {
    pub schema_version: u32,
    /// Stable identity assigned by the memory store.
    pub record_id: String,
    /// Time Symthaea recorded the record.
    pub recorded_at: DateTime<Utc>,
    /// Time in the world to which the content applies.
    pub valid_time: Option<ValidTimeInterval>,
    pub session_id: Option<String>,
    pub episode_id: Option<String>,
    /// Parent memory records from which this record was derived.
    pub source_record_ids: Vec<String>,
    /// Evidence artifacts referenced by this record.
    pub evidence_ids: Vec<String>,
    pub provenance: Option<Provenance>,
    pub initial_state: InitialMemoryState,
    pub payload: MemoryRecordPayload,
}

impl EvidenceLinkedMemoryRecord {
    /// Initial materialized state for replaying lifecycle events.
    pub fn initial_lifecycle_state(&self) -> MemoryLifecycleState {
        match self.initial_state {
            InitialMemoryState::Staged => MemoryLifecycleState::Staged,
            InitialMemoryState::Retained => MemoryLifecycleState::Retained,
        }
    }

    pub fn validate(&self) -> Result<(), MemoryContractError> {
        if self.schema_version != MEMORY_RECORD_SCHEMA_VERSION {
            return Err(MemoryContractError::UnsupportedSchemaVersion {
                expected: MEMORY_RECORD_SCHEMA_VERSION,
                actual: self.schema_version,
            });
        }
        validate_non_empty("record_id", &self.record_id)?;
        validate_optional_non_empty("session_id", self.session_id.as_deref())?;
        validate_optional_non_empty("episode_id", self.episode_id.as_deref())?;
        validate_references("source_record_ids", &self.source_record_ids)?;
        validate_references("evidence_ids", &self.evidence_ids)?;

        if self
            .source_record_ids
            .iter()
            .chain(self.evidence_ids.iter())
            .any(|id| id == &self.record_id)
        {
            return Err(MemoryContractError::SelfReferentialRecord);
        }
        if let Some(valid_time) = &self.valid_time {
            valid_time.validate()?;
        }
        if let Some(provenance) = &self.provenance {
            validate_non_empty("provenance.provider", &provenance.provider)?;
            validate_non_empty("provenance.provider_version", &provenance.provider_version)?;
            validate_non_empty("provenance.model_hash", &provenance.model_hash)?;
            validate_references("provenance.feature_flags", &provenance.feature_flags)?;
            validate_references("provenance.transformations", &provenance.transformations)?;
        }

        self.payload.validate(&self.evidence_ids)
    }
}

/// Materialized state reconstructed by replaying lifecycle events.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemoryLifecycleState {
    Staged,
    Retained,
    Contested,
    Superseded,
    Retracted,
    Expired,
}

/// Append-only transition applied to a memory record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemoryLifecycleTransition {
    Retain,
    Contest { conflicting_record_id: String },
    /// Resolve a contested record using a separately retained evidence artifact.
    /// This changes memory lifecycle status, not the objective truth of the claim.
    ResolveConflict { resolution_evidence_id: String },
    Supersede { replacement_record_id: String },
    Retract { reason: String },
    Expire { reason: String },
}

/// Immutable lifecycle event. Stores should append these and replay them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryLifecycleEvent {
    pub schema_version: u32,
    pub event_id: String,
    pub target_record_id: String,
    pub recorded_at: DateTime<Utc>,
    /// Evidence supporting this lifecycle decision.
    pub evidence_ids: Vec<String>,
    pub transition: MemoryLifecycleTransition,
}

/// Replay an ordered lifecycle log for one immutable memory record.
///
/// The supplied order is the append order. Events for another record,
/// duplicate event IDs, and timestamps earlier than the previous event are
/// rejected rather than silently sorted or ignored.
pub fn replay_lifecycle(
    record: &EvidenceLinkedMemoryRecord,
    events: &[MemoryLifecycleEvent],
) -> Result<MemoryLifecycleState, MemoryContractError> {
    record.validate()?;

    let mut state = record.initial_lifecycle_state();
    let mut previous_time = record.recorded_at.clone();
    let mut seen_event_ids = HashSet::with_capacity(events.len());

    for event in events {
        event.validate()?;

        if event.target_record_id != record.record_id {
            return Err(MemoryContractError::LifecycleTargetMismatch {
                expected: record.record_id.clone(),
                actual: event.target_record_id.clone(),
            });
        }
        if !seen_event_ids.insert(event.event_id.as_str()) {
            return Err(MemoryContractError::DuplicateLifecycleEvent(
                event.event_id.clone(),
            ));
        }
        if event.recorded_at < previous_time {
            return Err(MemoryContractError::OutOfOrderLifecycleEvent {
                event_id: event.event_id.clone(),
                previous_at: previous_time,
                current_at: event.recorded_at.clone(),
            });
        }

        state = event.apply_to(state)?;
        previous_time = event.recorded_at.clone();
    }

    Ok(state)
}

impl MemoryLifecycleEvent {
    pub fn validate(&self) -> Result<(), MemoryContractError> {
        if self.schema_version != MEMORY_LIFECYCLE_SCHEMA_VERSION {
            return Err(MemoryContractError::UnsupportedLifecycleSchemaVersion {
                expected: MEMORY_LIFECYCLE_SCHEMA_VERSION,
                actual: self.schema_version,
            });
        }
        validate_non_empty("event_id", &self.event_id)?;
        validate_non_empty("target_record_id", &self.target_record_id)?;
        validate_references("lifecycle.evidence_ids", &self.evidence_ids)?;
        match &self.transition {
            MemoryLifecycleTransition::Retain => Ok(()),
            MemoryLifecycleTransition::Contest { conflicting_record_id } => {
                validate_non_empty("conflicting_record_id", conflicting_record_id)?;
                if conflicting_record_id == &self.target_record_id {
                    return Err(MemoryContractError::SelfReferentialRecord);
                }
                if !self.evidence_ids.iter().any(|id| id == conflicting_record_id) {
                    return Err(MemoryContractError::UnlinkedEvidence(
                        conflicting_record_id.clone(),
                    ));
                }
                Ok(())
            }
            MemoryLifecycleTransition::ResolveConflict { resolution_evidence_id } => {
                validate_non_empty("resolution_evidence_id", resolution_evidence_id)?;
                if !self.evidence_ids.iter().any(|id| id == resolution_evidence_id) {
                    return Err(MemoryContractError::UnlinkedEvidence(
                        resolution_evidence_id.clone(),
                    ));
                }
                Ok(())
            }
            MemoryLifecycleTransition::Supersede { replacement_record_id } => {
                validate_non_empty("replacement_record_id", replacement_record_id)?;
                if replacement_record_id == &self.target_record_id {
                    return Err(MemoryContractError::SelfReferentialRecord);
                }
                Ok(())
            }
            MemoryLifecycleTransition::Retract { reason }
            | MemoryLifecycleTransition::Expire { reason } => {
                validate_non_empty("transition.reason", reason)
            }
        }
    }

    /// Pure deterministic state transition. The event itself remains immutable.
    pub fn apply_to(
        &self,
        current: MemoryLifecycleState,
    ) -> Result<MemoryLifecycleState, MemoryContractError> {
        self.validate()?;
        use MemoryLifecycleState as State;
        use MemoryLifecycleTransition as Transition;

        match (&self.transition, current) {
            (Transition::Retain, State::Staged) => Ok(State::Retained),
            (
                Transition::Contest { .. },
                State::Staged | State::Retained | State::Contested,
            ) => Ok(State::Contested),
            (Transition::ResolveConflict { .. }, State::Contested) => Ok(State::Retained),
            (Transition::Supersede { .. }, State::Staged | State::Retained | State::Contested) => {
                Ok(State::Superseded)
            }
            (Transition::Retract { .. }, State::Staged | State::Retained | State::Contested) => {
                Ok(State::Retracted)
            }
            (Transition::Expire { .. }, State::Staged | State::Retained | State::Contested) => {
                Ok(State::Expired)
            }
            _ => Err(MemoryContractError::InvalidLifecycleTransition {
                current,
                transition: self.transition.clone(),
            }),
        }
    }
}

fn validate_non_empty(field: &'static str, value: &str) -> Result<(), MemoryContractError> {
    if value.trim().is_empty() {
        Err(MemoryContractError::EmptyField(field))
    } else {
        Ok(())
    }
}

fn validate_optional_non_empty(
    field: &'static str,
    value: Option<&str>,
) -> Result<(), MemoryContractError> {
    if value.is_some_and(|value| value.trim().is_empty()) {
        Err(MemoryContractError::EmptyField(field))
    } else {
        Ok(())
    }
}

fn validate_references(
    field: &'static str,
    references: &[String],
) -> Result<(), MemoryContractError> {
    let mut seen = HashSet::with_capacity(references.len());
    for reference in references {
        validate_non_empty(field, reference)?;
        if !seen.insert(reference.as_str()) {
            return Err(MemoryContractError::DuplicateReference {
                field,
                reference: reference.clone(),
            });
        }
    }
    Ok(())
}

/// Reconstruct the lifecycle state that was known at a historical system time.
///
/// The complete log is validated first, even when some events are later than
/// `known_at`. This prevents a corrupt future event from being hidden by an
/// earlier-time query. Only events recorded at or before `known_at` affect the
/// returned state.
pub fn replay_lifecycle_as_of(
    record: &EvidenceLinkedMemoryRecord,
    events: &[MemoryLifecycleEvent],
    known_at: &DateTime<Utc>,
) -> Result<MemoryLifecycleState, MemoryContractError> {
    if &record.recorded_at > known_at {
        return Err(MemoryContractError::RecordNotYetRecorded);
    }

    // Validate the entire append-only history, including events after known_at.
    replay_lifecycle(record, events)?;

    let known_events: Vec<MemoryLifecycleEvent> = events
        .iter()
        .filter(|event| &event.recorded_at <= known_at)
        .cloned()
        .collect();

    replay_lifecycle(record, &known_events)
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MemoryContractError {
    #[error("field {0} must be non-empty")]
    EmptyField(&'static str),
    #[error("unsupported schema version {actual}; expected {expected}")]
    UnsupportedSchemaVersion { expected: u32, actual: u32 },
    #[error("valid-time interval must have valid_from < valid_until")]
    InvalidValidTimeInterval,
    #[error("memory record was not yet recorded at the requested knowledge time")]
    RecordNotYetRecorded,
    #[error("unsupported lifecycle schema version {actual}; expected {expected}")]
    UnsupportedLifecycleSchemaVersion { expected: u32, actual: u32 },
    #[error("observation content-identity check failed: {0}")]
    InvalidObservation(String),
    #[error("hypothesis confidence must be finite and in [0, 1]")]
    InvalidConfidence,
    #[error("evidence reference {0} is not linked by this memory record")]
    UnlinkedEvidence(String),
    #[error("duplicate reference {reference} in {field}")]
    DuplicateReference { field: &'static str, reference: String },
    #[error("record or transition refers to itself")]
    SelfReferentialRecord,
    #[error("lifecycle event targets {actual}, expected {expected}")]
    LifecycleTargetMismatch { expected: String, actual: String },
    #[error("duplicate lifecycle event ID {0}")]
    DuplicateLifecycleEvent(String),
    #[error("lifecycle event {event_id} is out of timestamp order")]
    OutOfOrderLifecycleEvent {
        event_id: String,
        previous_at: DateTime<Utc>,
        current_at: DateTime<Utc>,
    },
    #[error("transition {transition:?} is invalid from state {current:?}")]
    InvalidLifecycleTransition {
        current: MemoryLifecycleState,
        transition: MemoryLifecycleTransition,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use symthaea_communication::{Modality, SensorCalibration, TimeSpan};

    fn utc(value: &str) -> DateTime<Utc> {
        DateTime::parse_from_rfc3339(value)
            .expect("fixture timestamp")
            .with_timezone(&Utc)
    }

    fn observation() -> SignalObservation {
        let mut value = SignalObservation {
            id: String::new(),
            modality: Modality::Text { language: Some("en".into()), script: None },
            samples: Vec::new(),
            features: BTreeMap::new(),
            original_text: Some("The service was unavailable at 09:00 UTC.".into()),
            normalized_text: None,
            uncertain_spans: Vec::new(),
            timing: TimeSpan { start_s: 0.0, end_s: 1.0 },
            location: None,
            calibration: SensorCalibration::default(),
            source_identity: Some("fixture:operator-report".into()),
            environment: BTreeMap::new(),
        };
        value.refresh_id().expect("content-derived observation ID");
        value
    }

    fn record() -> EvidenceLinkedMemoryRecord {
        EvidenceLinkedMemoryRecord {
            schema_version: MEMORY_RECORD_SCHEMA_VERSION,
            record_id: "memory:observation:001".into(),
            recorded_at: utc("2026-12-16T10:00:00Z"),
            valid_time: Some(ValidTimeInterval {
                valid_from: Some(utc("2026-12-16T09:00:00Z")),
                valid_until: Some(utc("2026-12-16T09:30:00Z")),
            }),
            session_id: Some("session:001".into()),
            episode_id: Some("episode:001".into()),
            source_record_ids: Vec::new(),
            evidence_ids: Vec::new(),
            provenance: None,
            initial_state: InitialMemoryState::Staged,
            payload: MemoryRecordPayload::Observation(observation()),
        }
    }

    fn lifecycle(transition: MemoryLifecycleTransition) -> MemoryLifecycleEvent {
        MemoryLifecycleEvent {
            schema_version: MEMORY_LIFECYCLE_SCHEMA_VERSION,
            event_id: "lifecycle:event:001".into(),
            target_record_id: "memory:observation:001".into(),
            recorded_at: utc("2026-12-16T10:05:00Z"),
            evidence_ids: Vec::new(),
            transition,
        }
    }

    #[test]
    fn content_addressed_observation_record_validates() {
        let value = record();
        assert_eq!(value.initial_lifecycle_state(), MemoryLifecycleState::Staged);
        assert!(value.validate().is_ok());
    }

    #[test]
    fn unsupported_schema_versions_fail_closed() {
        let mut value = record();
        value.schema_version = MEMORY_RECORD_SCHEMA_VERSION + 1;
        assert_eq!(
            value.validate(),
            Err(MemoryContractError::UnsupportedSchemaVersion {
                expected: MEMORY_RECORD_SCHEMA_VERSION,
                actual: MEMORY_RECORD_SCHEMA_VERSION + 1,
            })
        );
    }

    #[test]
    fn mutated_observation_fails_identity_check() {
        let mut value = record();
        if let MemoryRecordPayload::Observation(observation) = &mut value.payload {
            observation.original_text = Some("Mutated after hashing".into());
        }
        assert!(matches!(value.validate(), Err(MemoryContractError::InvalidObservation(_))));
    }

    #[test]
    fn valid_time_interval_must_be_non_empty() {
        let mut value = record();
        value.valid_time = Some(ValidTimeInterval {
            valid_from: Some(utc("2026-12-16T09:00:00Z")),
            valid_until: Some(utc("2026-12-16T09:00:00Z")),
        });
        assert_eq!(value.validate(), Err(MemoryContractError::InvalidValidTimeInterval));
    }

    #[test]
    fn hypothesis_evidence_must_resolve_through_record_evidence_set() {
        let hypothesis = MeaningHypothesis {
            id: "hypothesis:service-status".into(),
            unit_ids: Vec::new(),
            referent: Some("service".into()),
            intent: None,
            event_frame: None,
            composition: Vec::new(),
            counter_hypotheses: Vec::new(),
            supporting_evidence: vec!["evidence:001".into()],
            contradicting_evidence: Vec::new(),
            confidence: 0.8,
        };
        let mut value = record();
        value.payload = MemoryRecordPayload::MeaningHypothesis(hypothesis);
        assert_eq!(
            value.validate(),
            Err(MemoryContractError::UnlinkedEvidence("evidence:001".into()))
        );
        value.evidence_ids.push("evidence:001".into());
        assert!(value.validate().is_ok());
    }

    #[test]
    fn lifecycle_replay_retains_contests_and_supersedes() {
        let retain = lifecycle(MemoryLifecycleTransition::Retain);
        assert_eq!(
            retain.apply_to(MemoryLifecycleState::Staged),
            Ok(MemoryLifecycleState::Retained)
        );

        let mut contest = lifecycle(MemoryLifecycleTransition::Contest {
            conflicting_record_id: "memory:observation:002".into(),
        });
        contest.evidence_ids.push("memory:observation:002".into());
        assert_eq!(
            contest.apply_to(MemoryLifecycleState::Retained),
            Ok(MemoryLifecycleState::Contested)
        );

        let mut resolve = lifecycle(MemoryLifecycleTransition::ResolveConflict {
            resolution_evidence_id: "evidence:adjudication:001".into(),
        });
        resolve.evidence_ids.push("evidence:adjudication:001".into());
        assert_eq!(
            resolve.apply_to(MemoryLifecycleState::Contested),
            Ok(MemoryLifecycleState::Retained)
        );

        let supersede = lifecycle(MemoryLifecycleTransition::Supersede {
            replacement_record_id: "memory:observation:003".into(),
        });
        assert_eq!(
            supersede.apply_to(MemoryLifecycleState::Contested),
            Ok(MemoryLifecycleState::Superseded)
        );
    }

    #[test]
    fn conflict_resolution_requires_a_linked_evidence_artifact() {
        let resolve = lifecycle(MemoryLifecycleTransition::ResolveConflict {
            resolution_evidence_id: "evidence:adjudication:001".into(),
        });
        assert_eq!(
            resolve.validate(),
            Err(MemoryContractError::UnlinkedEvidence(
                "evidence:adjudication:001".into()
            ))
        );
    }

    #[test]
    fn lifecycle_replay_is_bitemporal_and_as_of_safe() {
        let record = record();
        let mut retain = lifecycle(MemoryLifecycleTransition::Retain);
        retain.recorded_at = utc("2026-12-16T10:05:00Z");

        assert_eq!(
            replay_lifecycle_as_of(
                &record,
                &[retain.clone()],
                &utc("2026-12-16T10:04:59Z")
            ),
            Ok(MemoryLifecycleState::Staged)
        );
        assert_eq!(
            replay_lifecycle_as_of(
                &record,
                &[retain.clone()],
                &utc("2026-12-16T10:05:00Z")
            ),
            Ok(MemoryLifecycleState::Retained)
        );
        assert_eq!(
            replay_lifecycle_as_of(&record, &[], &utc("2026-12-16T09:59:59Z")),
            Err(MemoryContractError::RecordNotYetRecorded)
        );

        let mut supersede = lifecycle(MemoryLifecycleTransition::Supersede {
            replacement_record_id: "memory:observation:003".into(),
        });
        supersede.recorded_at = utc("2026-12-16T10:06:00Z");

        assert_eq!(
            replay_lifecycle_as_of(
                &record,
                &[retain.clone(), supersede.clone()],
                &utc("2026-12-16T10:05:30Z")
            ),
            Ok(MemoryLifecycleState::Retained)
        );
        assert_eq!(
            replay_lifecycle_as_of(&record, &[retain, supersede], &utc("2026-12-16T10:06:00Z")),
            Ok(MemoryLifecycleState::Superseded)
        );
    }

    #[test]
    fn lifecycle_log_replays_in_append_order() {
        let record = record();
        let mut events = vec![
            lifecycle(MemoryLifecycleTransition::Retain),
            lifecycle(MemoryLifecycleTransition::Contest {
                conflicting_record_id: "memory:observation:002".into(),
            }),
            lifecycle(MemoryLifecycleTransition::Supersede {
                replacement_record_id: "memory:observation:003".into(),
            }),
        ];
        events[0].event_id = "lifecycle:001".into();
        events[1].event_id = "lifecycle:002".into();
        events[1].evidence_ids.push("memory:observation:002".into());
        events[2].event_id = "lifecycle:003".into();
        events[1].recorded_at = utc("2026-12-16T10:06:00Z");
        events[2].recorded_at = utc("2026-12-16T10:07:00Z");

        assert_eq!(
            replay_lifecycle(&record, &events),
            Ok(MemoryLifecycleState::Superseded)
        );
    }

    #[test]
    fn lifecycle_log_rejects_wrong_target_and_out_of_order_events() {
        let record = record();
        let mut first = lifecycle(MemoryLifecycleTransition::Retain);
        first.event_id = "lifecycle:001".into();
        let mut second = lifecycle(MemoryLifecycleTransition::Contest {
            conflicting_record_id: "memory:observation:002".into(),
        });
        second.event_id = "lifecycle:002".into();
        second.evidence_ids.push("memory:observation:002".into());
        second.target_record_id = "memory:other".into();

        assert!(matches!(
            replay_lifecycle(&record, &[first.clone(), second]),
            Err(MemoryContractError::LifecycleTargetMismatch { .. })
        ));

        let mut later = first.clone();
        later.recorded_at = utc("2026-12-16T10:06:00Z");
        let mut earlier = lifecycle(MemoryLifecycleTransition::Contest {
            conflicting_record_id: "memory:observation:002".into(),
        });
        earlier.event_id = "lifecycle:002".into();
        earlier.evidence_ids.push("memory:observation:002".into());
        earlier.recorded_at = utc("2026-12-16T10:04:00Z");
        assert!(matches!(
            replay_lifecycle(&record, &[later, earlier]),
            Err(MemoryContractError::OutOfOrderLifecycleEvent { .. })
        ));
    }

    #[test]
    fn terminal_states_cannot_be_revived() {
        let retain = lifecycle(MemoryLifecycleTransition::Retain);
        for state in [
            MemoryLifecycleState::Superseded,
            MemoryLifecycleState::Retracted,
            MemoryLifecycleState::Expired,
        ] {
            assert!(matches!(
                retain.apply_to(state),
                Err(MemoryContractError::InvalidLifecycleTransition { .. })
            ));
        }
    }

    #[test]
    fn lifecycle_rejects_self_supersession_and_empty_reason() {
        let self_supersede = lifecycle(MemoryLifecycleTransition::Supersede {
            replacement_record_id: "memory:observation:001".into(),
        });
        assert_eq!(self_supersede.validate(), Err(MemoryContractError::SelfReferentialRecord));

        let empty_retraction = lifecycle(MemoryLifecycleTransition::Retract {
            reason: "  ".into(),
        });
        assert_eq!(
            empty_retraction.validate(),
            Err(MemoryContractError::EmptyField("transition.reason"))
        );
    }
}
