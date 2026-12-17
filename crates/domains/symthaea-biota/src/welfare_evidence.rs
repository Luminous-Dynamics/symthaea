// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
//! Evidence primitives for animal-centred welfare assessment.
//!
//! This module deliberately does not infer subjective experience, diagnose disease,
//! or emit actuator commands. It preserves three distinctions that downstream
//! systems must not collapse:
//! - an observation was captured vs. it was not captured;
//! - a resource exists vs. an individual animal can access and use it;
//! - a recorded choice vs. a missing session or a session with no selection.
//!
//! Welfare domains remain separate. There is no compensatory scalar welfare score.

use std::collections::BTreeSet;

/// Three-valued evidence state. Unknown is not false and is never treated as support.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvidenceState {
    Supported,
    Refuted,
    Unknown,
}

impl EvidenceState {
    /// Conjunction for claims that require every prerequisite.
    /// Empty input is Unknown rather than vacuously Supported.
    pub fn conjunction(states: impl IntoIterator<Item = EvidenceState>) -> EvidenceState {
        let mut saw_any = false;
        let mut saw_unknown = false;
        for state in states {
            saw_any = true;
            match state {
                EvidenceState::Refuted => return EvidenceState::Refuted,
                EvidenceState::Unknown => saw_unknown = true,
                EvidenceState::Supported => {}
            }
        }
        if !saw_any || saw_unknown {
            EvidenceState::Unknown
        } else {
            EvidenceState::Supported
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MissingObservationReason {
    SensorUnavailable,
    Occluded,
    NetworkUnavailable,
    OperatorUnavailable,
    PermissionUnavailable,
    DeviceRemoved,
    Unknown,
}

/// Whether an observation exists. NotCaptured never encodes an animal behaviour.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ObservationStatus {
    Captured {
        observation_id: String,
        source_id: String,
        observed_at_unix_ms: u64,
    },
    NotCaptured {
        scheduled_at_unix_ms: u64,
        reason: MissingObservationReason,
    },
}

impl ObservationStatus {
    pub fn validate(&self) -> Result<(), &'static str> {
        match self {
            ObservationStatus::Captured {
                observation_id,
                source_id,
                ..
            } if observation_id.trim().is_empty() || source_id.trim().is_empty() => {
                Err("captured observations require non-empty observation and source IDs")
            }
            _ => Ok(()),
        }
    }

    pub fn was_captured(&self) -> bool {
        matches!(self, ObservationStatus::Captured { .. })
    }

    /// Capture status describes data availability, not the animal's state.
    pub fn data_availability(&self) -> EvidenceState {
        match self {
            ObservationStatus::Captured { .. } => EvidenceState::Supported,
            ObservationStatus::NotCaptured { .. } => EvidenceState::Unknown,
        }
    }
}

/// Resource opportunity is evaluated for one animal (or a defined cohort),
/// at a stated time window. observed_use is deliberately separate from access:
/// non-use does not prove inaccessibility or dispreference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceOpportunity {
    pub resource_present: EvidenceState,
    pub functioning: EvidenceState,
    pub reachable: EvidenceState,
    pub physically_accessible: EvidenceState,
    pub suitable_for_subject: EvidenceState,
    pub capacity_sufficient: EvidenceState,
    pub social_access_unimpeded: EvidenceState,
    pub observed_use: EvidenceState,
}

impl ResourceOpportunity {
    /// Access is supported only when every prerequisite is supported.
    /// A known failed prerequisite refutes access; missing evidence stays Unknown.
    pub fn access(&self) -> EvidenceState {
        EvidenceState::conjunction([
            self.resource_present,
            self.functioning,
            self.reachable,
            self.physically_accessible,
            self.suitable_for_subject,
            self.capacity_sufficient,
            self.social_access_unimpeded,
        ])
    }

    pub fn use_was_observed(&self) -> EvidenceState {
        self.observed_use
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoSelectionReason {
    NoOptionSelected,
    VoluntaryWithdrawal,
    SessionEnded,
    Other,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChoiceObservation {
    Selected { alternative_id: String },
    NoSelection { reason: NoSelectionReason },
    NotCaptured { reason: MissingObservationReason },
}

impl ChoiceObservation {
    pub fn validate(&self) -> Result<(), &'static str> {
        match self {
            ChoiceObservation::Selected { alternative_id }
                if alternative_id.trim().is_empty() =>
            {
                Err("a selected alternative requires a non-empty ID")
            }
            _ => Ok(()),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChoiceSession {
    pub session_id: String,
    /// Integer day index from the preregistered study clock.
    pub day_index: u32,
    pub observation: ChoiceObservation,
    pub alternatives_simultaneously_available: EvidenceState,
    pub positions_counterbalanced: EvidenceState,
    pub voluntary_participation: EvidenceState,
    pub safe_exit_available: EvidenceState,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChoiceAssay {
    pub preregistered: bool,
    pub minimum_captured_sessions: usize,
    pub minimum_distinct_days: usize,
    pub sessions: Vec<ChoiceSession>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChoiceHoldReason {
    NotPreregistered,
    InvalidMinimums,
    DuplicateSessionId,
    InvalidObservation,
    ProtocolNotDemonstrated,
    InsufficientCapturedSessions,
    InsufficientDistinctDays,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChoiceAssayDecision {
    Hold(ChoiceHoldReason),
    AdmissibleDescriptiveEvidence {
        captured_sessions: usize,
        selected_sessions: usize,
        no_selection_sessions: usize,
        not_captured_sessions: usize,
        distinct_days: usize,
    },
}

impl ChoiceAssay {
    /// Admits only descriptive records from a preregistered, voluntary,
    /// multi-session protocol. It does not infer subjective preference.
    pub fn evaluate(&self) -> ChoiceAssayDecision {
        if !self.preregistered {
            return ChoiceAssayDecision::Hold(ChoiceHoldReason::NotPreregistered);
        }
        if self.minimum_captured_sessions == 0 || self.minimum_distinct_days == 0 {
            return ChoiceAssayDecision::Hold(ChoiceHoldReason::InvalidMinimums);
        }

        let mut session_ids = BTreeSet::new();
        let mut days = BTreeSet::new();
        let mut captured = 0usize;
        let mut selected = 0usize;
        let mut no_selection = 0usize;
        let mut not_captured = 0usize;

        for session in &self.sessions {
            if session.session_id.trim().is_empty() || !session_ids.insert(&session.session_id) {
                return ChoiceAssayDecision::Hold(ChoiceHoldReason::DuplicateSessionId);
            }
            if session.observation.validate().is_err() {
                return ChoiceAssayDecision::Hold(ChoiceHoldReason::InvalidObservation);
            }

            match &session.observation {
                ChoiceObservation::NotCaptured { .. } => {
                    not_captured += 1;
                    continue;
                }
                ChoiceObservation::Selected { .. } => selected += 1,
                ChoiceObservation::NoSelection { .. } => no_selection += 1,
            }

            if EvidenceState::conjunction([
                session.alternatives_simultaneously_available,
                session.positions_counterbalanced,
                session.voluntary_participation,
                session.safe_exit_available,
            ]) != EvidenceState::Supported
            {
                return ChoiceAssayDecision::Hold(ChoiceHoldReason::ProtocolNotDemonstrated);
            }

            captured += 1;
            days.insert(session.day_index);
        }

        if captured < self.minimum_captured_sessions {
            return ChoiceAssayDecision::Hold(ChoiceHoldReason::InsufficientCapturedSessions);
        }
        if days.len() < self.minimum_distinct_days {
            return ChoiceAssayDecision::Hold(ChoiceHoldReason::InsufficientDistinctDays);
        }

        ChoiceAssayDecision::AdmissibleDescriptiveEvidence {
            captured_sessions: captured,
            selected_sessions: selected,
            no_selection_sessions: no_selection,
            not_captured_sessions: not_captured,
            distinct_days: days.len(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum WelfareDomain {
    NutritionAndHydration,
    PhysicalEnvironment,
    HealthAndComfort,
    BehaviouralAgency,
    SocialRelationships,
    PositiveExperienceIndicators,
    IntegratedCare,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutcomeChange {
    Improved,
    NoMaterialChange,
    Deteriorated,
    Unknown,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DomainOutcome {
    pub domain: WelfareDomain,
    pub primary: bool,
    pub change: OutcomeChange,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WelfareOutcomeReview {
    pub required_domains: Vec<WelfareDomain>,
    pub outcomes: Vec<DomainOutcome>,
    pub adverse_events_reviewed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutcomeHoldReason {
    NoRequiredDomains,
    DuplicateRequiredDomain,
    DuplicateOutcomeDomain,
    MissingRequiredDomain,
    UnknownOutcome,
    AdverseEventsNotReviewed,
    NoPrimaryOutcome,
    NoPrimaryImprovement,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WelfareOutcomeDecision {
    Hold(OutcomeHoldReason),
    BlockMaterialDeterioration,
    PassNonCompensatoryReview,
}

impl WelfareOutcomeReview {
    /// Non-compensatory gate: any assessed domain deterioration blocks.
    /// Unknown required domains or incomplete adverse-event review hold.
    /// At least one declared primary outcome must improve.
    pub fn evaluate(&self) -> WelfareOutcomeDecision {
        if self.required_domains.is_empty() {
            return WelfareOutcomeDecision::Hold(OutcomeHoldReason::NoRequiredDomains);
        }
        let mut required = BTreeSet::new();
        for domain in &self.required_domains {
            if !required.insert(domain.clone()) {
                return WelfareOutcomeDecision::Hold(OutcomeHoldReason::DuplicateRequiredDomain);
            }
        }

        let mut seen = BTreeSet::new();
        for outcome in &self.outcomes {
            if !seen.insert(outcome.domain.clone()) {
                return WelfareOutcomeDecision::Hold(OutcomeHoldReason::DuplicateOutcomeDomain);
            }
        }

        if required.iter().any(|domain| !seen.contains(domain)) {
            return WelfareOutcomeDecision::Hold(OutcomeHoldReason::MissingRequiredDomain);
        }
        if !self.adverse_events_reviewed {
            return WelfareOutcomeDecision::Hold(OutcomeHoldReason::AdverseEventsNotReviewed);
        }

        let mut has_primary = false;
        let mut primary_improved = false;
        for outcome in &self.outcomes {
            if !required.contains(&outcome.domain) {
                continue;
            }
            if outcome.change == OutcomeChange::Deteriorated {
                return WelfareOutcomeDecision::BlockMaterialDeterioration;
            }
            if outcome.change == OutcomeChange::Unknown {
                return WelfareOutcomeDecision::Hold(OutcomeHoldReason::UnknownOutcome);
            }
            if outcome.primary {
                has_primary = true;
                if outcome.change == OutcomeChange::Improved {
                    primary_improved = true;
                }
            }
        }

        if !has_primary {
            return WelfareOutcomeDecision::Hold(OutcomeHoldReason::NoPrimaryOutcome);
        }
        if !primary_improved {
            return WelfareOutcomeDecision::Hold(OutcomeHoldReason::NoPrimaryImprovement);
        }
        WelfareOutcomeDecision::PassNonCompensatoryReview
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn supported_resource() -> ResourceOpportunity {
        ResourceOpportunity {
            resource_present: EvidenceState::Supported,
            functioning: EvidenceState::Supported,
            reachable: EvidenceState::Supported,
            physically_accessible: EvidenceState::Supported,
            suitable_for_subject: EvidenceState::Supported,
            capacity_sufficient: EvidenceState::Supported,
            social_access_unimpeded: EvidenceState::Supported,
            observed_use: EvidenceState::Unknown,
        }
    }

    fn choice_session(id: &str, day: u32, observation: ChoiceObservation) -> ChoiceSession {
        ChoiceSession {
            session_id: id.into(),
            day_index: day,
            observation,
            alternatives_simultaneously_available: EvidenceState::Supported,
            positions_counterbalanced: EvidenceState::Supported,
            voluntary_participation: EvidenceState::Supported,
            safe_exit_available: EvidenceState::Supported,
        }
    }

    #[test]
    fn missing_observation_is_unknown_not_negative() {
        let status = ObservationStatus::NotCaptured {
            scheduled_at_unix_ms: 100,
            reason: MissingObservationReason::Occluded,
        };
        assert_eq!(status.data_availability(), EvidenceState::Unknown);
        assert!(!status.was_captured());
    }

    #[test]
    fn captured_observation_requires_ids() {
        let status = ObservationStatus::Captured {
            observation_id: "".into(),
            source_id: "camera-1".into(),
            observed_at_unix_ms: 100,
        };
        assert!(status.validate().is_err());
    }

    #[test]
    fn resource_access_requires_all_prerequisites() {
        assert_eq!(supported_resource().access(), EvidenceState::Supported);
    }

    #[test]
    fn unknown_reachability_keeps_access_unknown() {
        let mut resource = supported_resource();
        resource.reachable = EvidenceState::Unknown;
        assert_eq!(resource.access(), EvidenceState::Unknown);
    }

    #[test]
    fn known_barrier_refutes_access() {
        let mut resource = supported_resource();
        resource.physically_accessible = EvidenceState::Refuted;
        assert_eq!(resource.access(), EvidenceState::Refuted);
    }

    #[test]
    fn non_use_does_not_refute_access() {
        let mut resource = supported_resource();
        resource.observed_use = EvidenceState::Refuted;
        assert_eq!(resource.access(), EvidenceState::Supported);
    }

    #[test]
    fn empty_conjunction_is_unknown() {
        assert_eq!(
            EvidenceState::conjunction([]),
            EvidenceState::Unknown
        );
    }

    #[test]
    fn choice_assay_counts_no_selection_separately_from_missing() {
        let assay = ChoiceAssay {
            preregistered: true,
            minimum_captured_sessions: 2,
            minimum_distinct_days: 2,
            sessions: vec![
                choice_session(
                    "s1",
                    1,
                    ChoiceObservation::Selected {
                        alternative_id: "shade-a".into(),
                    },
                ),
                choice_session(
                    "s2",
                    2,
                    ChoiceObservation::NoSelection {
                        reason: NoSelectionReason::VoluntaryWithdrawal,
                    },
                ),
                choice_session(
                    "s3",
                    3,
                    ChoiceObservation::NotCaptured {
                        reason: MissingObservationReason::SensorUnavailable,
                    },
                ),
            ],
        };
        assert_eq!(
            assay.evaluate(),
            ChoiceAssayDecision::AdmissibleDescriptiveEvidence {
                captured_sessions: 2,
                selected_sessions: 1,
                no_selection_sessions: 1,
                not_captured_sessions: 1,
                distinct_days: 2,
            }
        );
    }

    #[test]
    fn choice_assay_requires_preregistration() {
        let assay = ChoiceAssay {
            preregistered: false,
            minimum_captured_sessions: 1,
            minimum_distinct_days: 1,
            sessions: vec![choice_session(
                "s1",
                1,
                ChoiceObservation::NoSelection {
                    reason: NoSelectionReason::NoOptionSelected,
                },
            )],
        };
        assert_eq!(
            assay.evaluate(),
            ChoiceAssayDecision::Hold(ChoiceHoldReason::NotPreregistered)
        );
    }

    #[test]
    fn choice_assay_rejects_uncontrolled_opportunity() {
        let mut session = choice_session(
            "s1",
            1,
            ChoiceObservation::Selected {
                alternative_id: "shade-a".into(),
            },
        );
        session.safe_exit_available = EvidenceState::Unknown;
        let assay = ChoiceAssay {
            preregistered: true,
            minimum_captured_sessions: 1,
            minimum_distinct_days: 1,
            sessions: vec![session],
        };
        assert_eq!(
            assay.evaluate(),
            ChoiceAssayDecision::Hold(ChoiceHoldReason::ProtocolNotDemonstrated)
        );
    }

    fn outcome_review(change: OutcomeChange) -> WelfareOutcomeReview {
        WelfareOutcomeReview {
            required_domains: vec![
                WelfareDomain::HealthAndComfort,
                WelfareDomain::BehaviouralAgency,
            ],
            outcomes: vec![
                DomainOutcome {
                    domain: WelfareDomain::HealthAndComfort,
                    primary: true,
                    change,
                },
                DomainOutcome {
                    domain: WelfareDomain::BehaviouralAgency,
                    primary: false,
                    change: OutcomeChange::NoMaterialChange,
                },
            ],
            adverse_events_reviewed: true,
        }
    }

    #[test]
    fn outcome_review_passes_without_compensating_across_domains() {
        assert_eq!(
            outcome_review(OutcomeChange::Improved).evaluate(),
            WelfareOutcomeDecision::PassNonCompensatoryReview
        );
    }

    #[test]
    fn deterioration_blocks_even_if_primary_improves() {
        let mut review = outcome_review(OutcomeChange::Improved);
        review.outcomes[1].change = OutcomeChange::Deteriorated;
        assert_eq!(
            review.evaluate(),
            WelfareOutcomeDecision::BlockMaterialDeterioration
        );
    }

    #[test]
    fn unknown_domain_holds_outcome_claim() {
        let mut review = outcome_review(OutcomeChange::Improved);
        review.outcomes[1].change = OutcomeChange::Unknown;
        assert_eq!(
            review.evaluate(),
            WelfareOutcomeDecision::Hold(OutcomeHoldReason::UnknownOutcome)
        );
    }

    #[test]
    fn missing_adverse_event_review_holds() {
        let mut review = outcome_review(OutcomeChange::Improved);
        review.adverse_events_reviewed = false;
        assert_eq!(
            review.evaluate(),
            WelfareOutcomeDecision::Hold(OutcomeHoldReason::AdverseEventsNotReviewed)
        );
    }

    #[test]
    fn duplicate_outcome_domain_holds() {
        let mut review = outcome_review(OutcomeChange::Improved);
        review.outcomes.push(review.outcomes[0].clone());
        assert_eq!(
            review.evaluate(),
            WelfareOutcomeDecision::Hold(OutcomeHoldReason::DuplicateOutcomeDomain)
        );
    }
}
