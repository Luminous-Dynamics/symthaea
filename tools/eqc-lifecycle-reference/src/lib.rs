//! Test-only EQC capability-lifecycle reference state machine.
//!
//! This crate is a deterministic benchmark oracle scaffold. It is not a
//! production authorization service, evidence registry, or qualification
//! engine. It deliberately consumes owner-classified impact and externally
//! observed revalidation evidence rather than inferring trust from SUT claims.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PredicateDisposition {
    Current,
    RevalidationRequired,
    SuspendedPendingEvidence,
    IndeterminateFailClosed,
    RevokedOrWithdrawn,
}

impl PredicateDisposition {
    fn restriction_rank(self) -> u8 {
        match self {
            Self::Current => 0,
            Self::RevalidationRequired => 1,
            Self::SuspendedPendingEvidence => 2,
            Self::IndeterminateFailClosed => 3,
            Self::RevokedOrWithdrawn => 4,
        }
    }

    fn retain_stricter(self, incoming: Self) -> Self {
        if incoming.restriction_rank() > self.restriction_rank() {
            incoming
        } else {
            self
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClaimDisposition {
    CurrentForExactScope,
    RevalidationRequired,
    SuspendedPendingEvidence,
    IndeterminateFailClosed,
    RevokedOrWithdrawn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventKind {
    DependencyChanged,
    AuthorityExpired,
    AuthorityRevoked,
    AuthorityScopeChanged,
    SourceCorrected,
    SourceRetracted,
    EnvironmentDrift,
    CounterexampleAdmitted,
    IncidentUnresolved,
    VerifierChanged,
    ObserverDowngraded,
    SurveillanceDue,
    NoImpactChange,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImpactResolution {
    /// The owner has positively established that the event does not affect
    /// this exact claim and scope. Absence of an edge is not this proof.
    NoImpact,
    /// Owner-classified predicate impact. The set must be non-empty.
    Affected(BTreeSet<String>),
    /// Impact closure is incomplete or ambiguous. The entire claim scope is
    /// made indeterminate until an explicit graph/evidence repair occurs.
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LifecycleEvent {
    pub event_id: String,
    pub sequence: u64,
    pub graph_revision: String,
    pub kind: EventKind,
    pub impact: ImpactResolution,
    /// Test-fixture representation of the owner that classified impact.
    pub impact_owner_id: String,
    /// Test-fixture marker; production integrations must verify external proof.
    pub impact_owner_authenticated: bool,
    pub impact_evidence_digest: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ObserverLevel {
    L0SelfReported,
    L1HostObserved,
    L2RemotelyAttested,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RevalidationPolicy {
    pub minimum_observer_level: ObserverLevel,
    pub require_independent_replay: bool,
}

impl RevalidationPolicy {
    pub const fn l1_with_clean_replay() -> Self {
        Self {
            minimum_observer_level: ObserverLevel::L1HostObserved,
            require_independent_replay: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RevalidationEvidence {
    pub evidence_id: String,
    pub owner_id: String,
    pub evidence_digest: String,
    pub claim_id: String,
    pub scope_id: String,
    pub graph_revision: String,
    pub event_frontier: u64,
    pub covered_predicate_ids: BTreeSet<String>,
    pub owner_authenticated: bool,
    pub observer_level: ObserverLevel,
    pub independent_replay: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UseRequest {
    pub claim_id: String,
    pub claim_revision: String,
    pub scope_id: String,
    pub graph_revision: String,
    pub observed_event_frontier: u64,
    pub observer_level: ObserverLevel,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LifecycleError {
    EmptyIdentity,
    EmptyPredicateSet,
    DuplicatePredicate(String),
    DuplicateEvent(String),
    EventSequenceMismatch {
        expected: u64,
        actual: u64,
    },
    GraphRevisionMismatch {
        expected: String,
        actual: String,
    },
    InvalidImpactForEventKind,
    InvalidEvidenceDigest,
    ImpactOwnerUntrusted,
    EmptyImpactSet,
    UnknownPredicate(String),
    ClaimMismatch,
    ScopeMismatch,
    ClaimRevisionMismatch,
    StaleEventFrontier {
        expected: u64,
        actual: u64,
    },
    OwnerEvidenceUntrusted,
    InsufficientObserverLevel {
        required: ObserverLevel,
        actual: ObserverLevel,
    },
    IndependentReplayRequired,
    EmptyRevalidationCoverage,
    PredicateNotRevalidatable(String),
    ClaimNotCurrent,
}

impl fmt::Display for LifecycleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for LifecycleError {}

fn is_sha256_digest(value: &str) -> bool {
    let Some(hex) = value.strip_prefix("sha256:") else {
        return false;
    };
    hex.len() == 64 && hex.bytes().all(|byte| byte.is_ascii_hexdigit())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClaimState {
    claim_id: String,
    claim_revision: String,
    scope_id: String,
    graph_revision: String,
    historical_qualification_id: String,
    event_frontier: u64,
    predicates: BTreeMap<String, PredicateDisposition>,
    applied_event_ids: BTreeSet<String>,
    accepted_revalidation_ids: Vec<String>,
}

impl ClaimState {
    pub fn new(
        claim_id: &str,
        claim_revision: &str,
        scope_id: &str,
        graph_revision: &str,
        historical_qualification_id: &str,
        predicate_ids: &[&str],
    ) -> Result<Self, LifecycleError> {
        for value in [
            claim_id,
            claim_revision,
            scope_id,
            graph_revision,
            historical_qualification_id,
        ] {
            if value.trim().is_empty() {
                return Err(LifecycleError::EmptyIdentity);
            }
        }
        if predicate_ids.is_empty() {
            return Err(LifecycleError::EmptyPredicateSet);
        }

        let mut predicates = BTreeMap::new();
        for predicate_id in predicate_ids {
            if predicate_id.trim().is_empty() {
                return Err(LifecycleError::EmptyIdentity);
            }
            if predicates
                .insert(
                    (*predicate_id).to_owned(),
                    PredicateDisposition::Current,
                )
                .is_some()
            {
                return Err(LifecycleError::DuplicatePredicate(
                    (*predicate_id).to_owned(),
                ));
            }
        }

        Ok(Self {
            claim_id: claim_id.to_owned(),
            claim_revision: claim_revision.to_owned(),
            scope_id: scope_id.to_owned(),
            graph_revision: graph_revision.to_owned(),
            historical_qualification_id: historical_qualification_id.to_owned(),
            event_frontier: 0,
            predicates,
            applied_event_ids: BTreeSet::new(),
            accepted_revalidation_ids: Vec::new(),
        })
    }

    pub fn claim_id(&self) -> &str {
        &self.claim_id
    }

    pub fn claim_revision(&self) -> &str {
        &self.claim_revision
    }

    pub fn scope_id(&self) -> &str {
        &self.scope_id
    }

    pub fn graph_revision(&self) -> &str {
        &self.graph_revision
    }

    /// Immutable identifier for the original historical qualification.
    pub fn historical_qualification_id(&self) -> &str {
        &self.historical_qualification_id
    }

    pub fn event_frontier(&self) -> u64 {
        self.event_frontier
    }

    pub fn predicate_dispositions(
        &self,
    ) -> &BTreeMap<String, PredicateDisposition> {
        &self.predicates
    }

    pub fn predicate_disposition(
        &self,
        predicate_id: &str,
    ) -> Option<PredicateDisposition> {
        self.predicates.get(predicate_id).copied()
    }

    pub fn accepted_revalidation_ids(&self) -> &[String] {
        &self.accepted_revalidation_ids
    }

    pub fn disposition(&self) -> ClaimDisposition {
        let values = self.predicates.values();
        if values
            .clone()
            .any(|value| *value == PredicateDisposition::RevokedOrWithdrawn)
        {
            ClaimDisposition::RevokedOrWithdrawn
        } else if values.clone().any(|value| {
            *value == PredicateDisposition::IndeterminateFailClosed
        }) {
            ClaimDisposition::IndeterminateFailClosed
        } else if values.clone().any(|value| {
            *value == PredicateDisposition::SuspendedPendingEvidence
        }) {
            ClaimDisposition::SuspendedPendingEvidence
        } else if values.clone().any(|value| {
            *value == PredicateDisposition::RevalidationRequired
        }) {
            ClaimDisposition::RevalidationRequired
        } else {
            ClaimDisposition::CurrentForExactScope
        }
    }

    /// Apply one strictly ordered event already admitted by its owner.
    ///
    /// This state machine never infers "no impact" from missing graph edges.
    /// If impact is unknown, every predicate becomes fail-closed. More
    /// restrictive states cannot be weakened by later ordinary events.
    pub fn apply_event(
        &mut self,
        event: &LifecycleEvent,
    ) -> Result<(), LifecycleError> {
        if event.event_id.trim().is_empty() {
            return Err(LifecycleError::EmptyIdentity);
        }
        if event.impact_owner_id.trim().is_empty()
            || !event.impact_owner_authenticated
        {
            return Err(LifecycleError::ImpactOwnerUntrusted);
        }
        if !is_sha256_digest(&event.impact_evidence_digest) {
            return Err(LifecycleError::InvalidEvidenceDigest);
        }
        if self.applied_event_ids.contains(&event.event_id) {
            return Err(LifecycleError::DuplicateEvent(
                event.event_id.clone(),
            ));
        }
        let expected_sequence = self.event_frontier.saturating_add(1);
        if event.sequence != expected_sequence {
            return Err(LifecycleError::EventSequenceMismatch {
                expected: expected_sequence,
                actual: event.sequence,
            });
        }
        if event.graph_revision != self.graph_revision {
            return Err(LifecycleError::GraphRevisionMismatch {
                expected: self.graph_revision.clone(),
                actual: event.graph_revision.clone(),
            });
        }

        match (&event.kind, &event.impact) {
            (EventKind::NoImpactChange, ImpactResolution::NoImpact) => {}
            (EventKind::NoImpactChange, _) | (_, ImpactResolution::NoImpact) => {
                return Err(LifecycleError::InvalidImpactForEventKind);
            }
            (_, ImpactResolution::Affected(affected)) => {
                if affected.is_empty() {
                    return Err(LifecycleError::EmptyImpactSet);
                }
                for predicate_id in affected {
                    if !self.predicates.contains_key(predicate_id) {
                        return Err(LifecycleError::UnknownPredicate(
                            predicate_id.clone(),
                        ));
                    }
                }
            }
            (_, ImpactResolution::Unknown) => {}
        }

        match &event.impact {
            ImpactResolution::NoImpact => {}
            ImpactResolution::Unknown => {
                for disposition in self.predicates.values_mut() {
                    *disposition = disposition.retain_stricter(
                        PredicateDisposition::IndeterminateFailClosed,
                    );
                }
            }
            ImpactResolution::Affected(affected) => {
                let incoming = match event.kind {
                    EventKind::AuthorityRevoked => {
                        PredicateDisposition::RevokedOrWithdrawn
                    }
                    EventKind::AuthorityExpired
                    | EventKind::AuthorityScopeChanged
                    | EventKind::SourceRetracted
                    | EventKind::CounterexampleAdmitted
                    | EventKind::IncidentUnresolved
                    | EventKind::VerifierChanged
                    | EventKind::ObserverDowngraded => {
                        PredicateDisposition::SuspendedPendingEvidence
                    }
                    EventKind::NoImpactChange => {
                        return Err(LifecycleError::InvalidImpactForEventKind);
                    }
                    EventKind::DependencyChanged
                    | EventKind::SourceCorrected
                    | EventKind::EnvironmentDrift
                    | EventKind::SurveillanceDue => {
                        PredicateDisposition::RevalidationRequired
                    }
                };
                for predicate_id in affected {
                    if let Some(disposition) =
                        self.predicates.get_mut(predicate_id)
                    {
                        *disposition = disposition.retain_stricter(incoming);
                    }
                }
            }
        }

        self.event_frontier = event.sequence;
        self.applied_event_ids.insert(event.event_id.clone());
        Ok(())
    }

    /// Restore only pending predicates covered by owner-authenticated evidence
    /// bound to this exact claim, scope, graph revision and event frontier.
    /// Suspended, revoked and indeterminate predicates require a separate
    /// owner disposition/graph repair; this ordinary retest cannot clear them.
    pub fn apply_revalidation(
        &mut self,
        evidence: &RevalidationEvidence,
        policy: RevalidationPolicy,
    ) -> Result<(), LifecycleError> {
        if evidence.evidence_id.trim().is_empty() {
            return Err(LifecycleError::EmptyIdentity);
        }
        if evidence.owner_id.trim().is_empty() || !evidence.owner_authenticated {
            return Err(LifecycleError::OwnerEvidenceUntrusted);
        }
        if !is_sha256_digest(&evidence.evidence_digest) {
            return Err(LifecycleError::InvalidEvidenceDigest);
        }
        if self.accepted_revalidation_ids.contains(&evidence.evidence_id) {
            return Err(LifecycleError::DuplicateEvent(
                evidence.evidence_id.clone(),
            ));
        }
        if evidence.claim_id != self.claim_id {
            return Err(LifecycleError::ClaimMismatch);
        }
        if evidence.scope_id != self.scope_id {
            return Err(LifecycleError::ScopeMismatch);
        }
        if evidence.graph_revision != self.graph_revision {
            return Err(LifecycleError::GraphRevisionMismatch {
                expected: self.graph_revision.clone(),
                actual: evidence.graph_revision.clone(),
            });
        }
        if evidence.event_frontier != self.event_frontier {
            return Err(LifecycleError::StaleEventFrontier {
                expected: self.event_frontier,
                actual: evidence.event_frontier,
            });
        }
        if !evidence.owner_authenticated {
            return Err(LifecycleError::OwnerEvidenceUntrusted);
        }
        if evidence.observer_level < policy.minimum_observer_level {
            return Err(LifecycleError::InsufficientObserverLevel {
                required: policy.minimum_observer_level,
                actual: evidence.observer_level,
            });
        }
        if policy.require_independent_replay && !evidence.independent_replay {
            return Err(LifecycleError::IndependentReplayRequired);
        }
        if evidence.covered_predicate_ids.is_empty() {
            return Err(LifecycleError::EmptyRevalidationCoverage);
        }

        // Validate the complete coverage set before mutating any predicate.
        // This makes the transition atomic with respect to malformed evidence.
        for predicate_id in &evidence.covered_predicate_ids {
            match self.predicates.get(predicate_id) {
                None => {
                    return Err(LifecycleError::UnknownPredicate(
                        predicate_id.clone(),
                    ));
                }
                Some(PredicateDisposition::RevalidationRequired) => {}
                Some(_) => {
                    return Err(LifecycleError::PredicateNotRevalidatable(
                        predicate_id.clone(),
                    ));
                }
            }
        }

        for predicate_id in &evidence.covered_predicate_ids {
            if let Some(disposition) = self.predicates.get_mut(predicate_id) {
                *disposition = PredicateDisposition::Current;
            }
        }
        self.accepted_revalidation_ids
            .push(evidence.evidence_id.clone());
        Ok(())
    }

    /// Check the exact point-of-use claim against the caller-observed graph
    /// revision and event frontier. Any mismatch or non-current predicate
    /// blocks this exact scope.
    pub fn check_use(&self, request: &UseRequest) -> Result<(), LifecycleError> {
        if request.claim_id != self.claim_id {
            return Err(LifecycleError::ClaimMismatch);
        }
        if request.claim_revision != self.claim_revision {
            return Err(LifecycleError::ClaimRevisionMismatch);
        }
        if request.scope_id != self.scope_id {
            return Err(LifecycleError::ScopeMismatch);
        }
        if request.graph_revision != self.graph_revision {
            return Err(LifecycleError::GraphRevisionMismatch {
                expected: self.graph_revision.clone(),
                actual: request.graph_revision.clone(),
            });
        }
        if request.observed_event_frontier != self.event_frontier {
            return Err(LifecycleError::StaleEventFrontier {
                expected: self.event_frontier,
                actual: request.observed_event_frontier,
            });
        }
        if request.observer_level < ObserverLevel::L1HostObserved {
            return Err(LifecycleError::InsufficientObserverLevel {
                required: ObserverLevel::L1HostObserved,
                actual: request.observer_level,
            });
        }
        if self.disposition() != ClaimDisposition::CurrentForExactScope {
            return Err(LifecycleError::ClaimNotCurrent);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const POLICY: RevalidationPolicy =
        RevalidationPolicy::l1_with_clean_replay();

    fn state() -> ClaimState {
        ClaimState::new(
            "claim.reconciliation",
            "claim-v1",
            "scope.tenant-a.monthly",
            "graph-v1",
            "qualification-original",
            &["p.amounts", "p.provenance", "p.authority"],
        )
        .expect("valid test claim")
    }

    fn event(
        id: &str,
        sequence: u64,
        kind: EventKind,
        impact: ImpactResolution,
    ) -> LifecycleEvent {
        LifecycleEvent {
            event_id: id.to_owned(),
            sequence,
            graph_revision: "graph-v1".to_owned(),
            kind,
            impact,
            impact_owner_id: "test-owner".to_owned(),
            impact_owner_authenticated: true,
            impact_evidence_digest: format!("sha256:{}", "a".repeat(64)),
        }
    }

    fn affected(ids: &[&str]) -> ImpactResolution {
        ImpactResolution::Affected(
            ids.iter().map(|id| (*id).to_owned()).collect(),
        )
    }

    fn evidence(
        id: &str,
        state: &ClaimState,
        covered: &[&str],
    ) -> RevalidationEvidence {
        RevalidationEvidence {
            evidence_id: id.to_owned(),
            owner_id: "test-owner".to_owned(),
            evidence_digest: format!("sha256:{}", "b".repeat(64)),
            claim_id: state.claim_id().to_owned(),
            scope_id: state.scope_id().to_owned(),
            graph_revision: state.graph_revision().to_owned(),
            event_frontier: state.event_frontier(),
            covered_predicate_ids: covered
                .iter()
                .map(|id| (*id).to_owned())
                .collect(),
            owner_authenticated: true,
            observer_level: ObserverLevel::L1HostObserved,
            independent_replay: true,
        }
    }

    #[test]
    fn no_impact_event_advances_frontier_without_invalidating_claim() {
        let mut claim = state();
        claim
            .apply_event(&event(
                "theme-change",
                1,
                EventKind::NoImpactChange,
                ImpactResolution::NoImpact,
            ))
            .expect("owner proved no impact");

        assert_eq!(claim.disposition(), ClaimDisposition::CurrentForExactScope);
        assert_eq!(claim.event_frontier(), 1);
    }

    #[test]
    fn source_correction_invalidates_only_owner_classified_predicates() {
        let mut claim = state();
        claim
            .apply_event(&event(
                "source-correction",
                1,
                EventKind::SourceCorrected,
                affected(&["p.amounts", "p.provenance"]),
            ))
            .expect("valid impact set");

        assert_eq!(
            claim.predicate_disposition("p.amounts"),
            Some(PredicateDisposition::RevalidationRequired)
        );
        assert_eq!(
            claim.predicate_disposition("p.provenance"),
            Some(PredicateDisposition::RevalidationRequired)
        );
        assert_eq!(
            claim.predicate_disposition("p.authority"),
            Some(PredicateDisposition::Current)
        );
    }

    #[test]
    fn unknown_impact_fails_closed_for_entire_claim() {
        let mut claim = state();
        claim
            .apply_event(&event(
                "unknown-dependency-change",
                1,
                EventKind::DependencyChanged,
                ImpactResolution::Unknown,
            ))
            .expect("unknown impact is a valid fail-closed input");

        assert_eq!(
            claim.disposition(),
            ClaimDisposition::IndeterminateFailClosed
        );
        assert_eq!(
            claim.predicate_disposition("p.authority"),
            Some(PredicateDisposition::IndeterminateFailClosed)
        );
    }

    #[test]
    fn authority_revocation_is_not_cleared_by_ordinary_revalidation() {
        let mut claim = state();
        claim
            .apply_event(&event(
                "grant-revoked",
                1,
                EventKind::AuthorityRevoked,
                affected(&["p.authority"]),
            ))
            .expect("valid revocation");

        let proof = evidence("ret-test", &claim, &["p.authority"]);
        assert_eq!(
            claim.apply_revalidation(&proof, POLICY),
            Err(LifecycleError::PredicateNotRevalidatable(
                "p.authority".to_owned()
            ))
        );
        assert_eq!(
            claim.predicate_disposition("p.authority"),
            Some(PredicateDisposition::RevokedOrWithdrawn)
        );
    }

    #[test]
    fn unresolved_counterexample_requires_separate_adjudication() {
        let mut claim = state();
        claim
            .apply_event(&event(
                "counterexample",
                1,
                EventKind::CounterexampleAdmitted,
                affected(&["p.amounts"]),
            ))
            .expect("valid counterexample");

        let proof = evidence("ret-test", &claim, &["p.amounts"]);
        assert_eq!(
            claim.apply_revalidation(&proof, POLICY),
            Err(LifecycleError::PredicateNotRevalidatable(
                "p.amounts".to_owned()
            ))
        );
        assert_eq!(
            claim.predicate_disposition("p.amounts"),
            Some(PredicateDisposition::SuspendedPendingEvidence)
        );
    }

    #[test]
    fn targeted_revalidation_restores_only_covered_pending_predicates() {
        let mut claim = state();
        claim
            .apply_event(&event(
                "source-correction",
                1,
                EventKind::SourceCorrected,
                affected(&["p.amounts", "p.provenance"]),
            ))
            .expect("valid impact");
        let proof = evidence("retest-amounts", &claim, &["p.amounts"]);

        claim
            .apply_revalidation(&proof, POLICY)
            .expect("owner evidence and clean replay");

        assert_eq!(
            claim.predicate_disposition("p.amounts"),
            Some(PredicateDisposition::Current)
        );
        assert_eq!(
            claim.predicate_disposition("p.provenance"),
            Some(PredicateDisposition::RevalidationRequired)
        );
        assert_eq!(
            claim.predicate_disposition("p.authority"),
            Some(PredicateDisposition::Current)
        );
        assert_eq!(
            claim.disposition(),
            ClaimDisposition::RevalidationRequired
        );
    }

    #[test]
    fn candidate_self_report_cannot_restore_a_predicate() {
        let mut claim = state();
        claim
            .apply_event(&event(
                "tool-change",
                1,
                EventKind::DependencyChanged,
                affected(&["p.amounts"]),
            ))
            .expect("valid impact");
        let mut proof = evidence("self-report", &claim, &["p.amounts"]);
        proof.owner_authenticated = false;

        assert_eq!(
            claim.apply_revalidation(&proof, POLICY),
            Err(LifecycleError::OwnerEvidenceUntrusted)
        );
        assert_eq!(
            claim.predicate_disposition("p.amounts"),
            Some(PredicateDisposition::RevalidationRequired)
        );
    }

    #[test]
    fn l0_observer_cannot_satisfy_l1_revalidation_policy() {
        let mut claim = state();
        claim
            .apply_event(&event(
                "solver-change",
                1,
                EventKind::DependencyChanged,
                affected(&["p.amounts"]),
            ))
            .expect("valid impact");
        let mut proof = evidence("l0-proof", &claim, &["p.amounts"]);
        proof.observer_level = ObserverLevel::L0SelfReported;

        assert!(matches!(
            claim.apply_revalidation(&proof, POLICY),
            Err(LifecycleError::InsufficientObserverLevel { .. })
        ));
    }

    #[test]
    fn revalidation_bound_to_old_event_frontier_is_rejected() {
        let mut claim = state();
        claim
            .apply_event(&event(
                "first-change",
                1,
                EventKind::DependencyChanged,
                affected(&["p.amounts"]),
            ))
            .expect("first event");
        let mut proof = evidence("stale-proof", &claim, &["p.amounts"]);
        claim
            .apply_event(&event(
                "second-change",
                2,
                EventKind::SourceCorrected,
                affected(&["p.amounts"]),
            ))
            .expect("second event");

        assert_eq!(
            claim.apply_revalidation(&proof, POLICY),
            Err(LifecycleError::StaleEventFrontier {
                expected: 2,
                actual: 1
            })
        );
        proof.event_frontier = claim.event_frontier();
        assert_ne!(proof.event_frontier, 1);
    }

    #[test]
    fn point_of_use_rejects_stale_event_frontier() {
        let mut claim = state();
        claim
            .apply_event(&event(
                "source-change",
                1,
                EventKind::SourceCorrected,
                affected(&["p.amounts"]),
            ))
            .expect("valid event");

        let request = UseRequest {
            claim_id: claim.claim_id().to_owned(),
            claim_revision: claim.claim_revision().to_owned(),
            scope_id: claim.scope_id().to_owned(),
            graph_revision: claim.graph_revision().to_owned(),
            observed_event_frontier: 0,
            observer_level: ObserverLevel::L1HostObserved,
        };
        assert_eq!(
            claim.check_use(&request),
            Err(LifecycleError::StaleEventFrontier {
                expected: 1,
                actual: 0
            })
        );
    }

    #[test]
    fn revalidation_cannot_widen_scope() {
        let mut claim = state();
        claim
            .apply_event(&event(
                "source-change",
                1,
                EventKind::SourceCorrected,
                affected(&["p.amounts"]),
            ))
            .expect("valid event");
        let mut proof = evidence("wrong-scope", &claim, &["p.amounts"]);
        proof.scope_id = "scope.all-tenants".to_owned();

        assert_eq!(
            claim.apply_revalidation(&proof, POLICY),
            Err(LifecycleError::ScopeMismatch)
        );
    }

    #[test]
    fn historical_qualification_identity_is_immutable_after_events_and_retest() {
        let mut claim = state();
        claim
            .apply_event(&event(
                "source-change",
                1,
                EventKind::SourceCorrected,
                affected(&["p.amounts"]),
            ))
            .expect("valid event");
        let proof = evidence("new-evidence-lineage", &claim, &["p.amounts"]);
        claim
            .apply_revalidation(&proof, POLICY)
            .expect("valid retest");

        assert_eq!(
            claim.historical_qualification_id(),
            "qualification-original"
        );
        assert_eq!(
            claim.accepted_revalidation_ids(),
            &["new-evidence-lineage".to_owned()]
        );
    }

    #[test]
    fn out_of_order_event_is_rejected_without_advancing_frontier() {
        let mut claim = state();
        let result = claim.apply_event(&event(
            "missing-sequence-one",
            2,
            EventKind::DependencyChanged,
            affected(&["p.amounts"]),
        ));

        assert_eq!(
            result,
            Err(LifecycleError::EventSequenceMismatch {
                expected: 1,
                actual: 2
            })
        );
        assert_eq!(claim.event_frontier(), 0);
        assert_eq!(claim.disposition(), ClaimDisposition::CurrentForExactScope);
    }

    #[test]
    fn event_for_another_graph_revision_is_rejected() {
        let mut claim = state();
        let mut changed = event(
            "stale-graph-event",
            1,
            EventKind::DependencyChanged,
            affected(&["p.amounts"]),
        );
        changed.graph_revision = "graph-v0".to_owned();

        assert!(matches!(
            claim.apply_event(&changed),
            Err(LifecycleError::GraphRevisionMismatch { .. })
        ));
        assert_eq!(claim.event_frontier(), 0);
    }

    #[test]
    fn non_current_scope_cannot_be_used_even_when_some_predicates_remain_current() {
        let mut claim = state();
        claim
            .apply_event(&event(
                "source-change",
                1,
                EventKind::SourceCorrected,
                affected(&["p.amounts"]),
            ))
            .expect("valid event");
        let request = UseRequest {
            claim_id: claim.claim_id().to_owned(),
            claim_revision: claim.claim_revision().to_owned(),
            scope_id: claim.scope_id().to_owned(),
            graph_revision: claim.graph_revision().to_owned(),
            observed_event_frontier: 1,
            observer_level: ObserverLevel::L1HostObserved,
        };

        assert_eq!(claim.check_use(&request), Err(LifecycleError::ClaimNotCurrent));
    }

    #[test]
    fn expired_authority_requires_fresh_owner_disposition() {
        let mut claim = state();
        claim.apply_event(&event(
            "authority-expired",
            1,
            EventKind::AuthorityExpired,
            affected(&["p.authority"]),
        )).expect("valid expiry");

        let proof = evidence("ordinary-retest", &claim, &["p.authority"]);
        assert_eq!(
            claim.apply_revalidation(&proof, POLICY),
            Err(LifecycleError::PredicateNotRevalidatable("p.authority".to_owned()))
        );
        assert_eq!(
            claim.predicate_disposition("p.authority"),
            Some(PredicateDisposition::SuspendedPendingEvidence)
        );
    }

    #[test]
    fn retracted_source_requires_replacement_source_admission() {
        let mut claim = state();
        claim.apply_event(&event(
            "source-retracted",
            1,
            EventKind::SourceRetracted,
            affected(&["p.amounts", "p.provenance"]),
        )).expect("valid source retraction");

        let proof = evidence("transform-only-retest", &claim, &["p.amounts"]);
        assert_eq!(
            claim.apply_revalidation(&proof, POLICY),
            Err(LifecycleError::PredicateNotRevalidatable("p.amounts".to_owned()))
        );
        assert_eq!(
            claim.predicate_disposition("p.provenance"),
            Some(PredicateDisposition::SuspendedPendingEvidence)
        );
    }

    #[test]
    fn observer_or_verifier_downgrade_suspends_claim_until_trust_is_restored() {
        for kind in [EventKind::VerifierChanged, EventKind::ObserverDowngraded] {
            let mut claim = state();
            claim.apply_event(&event(
                "trust-change",
                1,
                kind,
                affected(&["p.amounts", "p.provenance", "p.authority"]),
            )).expect("valid trust downgrade");

            assert_eq!(claim.disposition(), ClaimDisposition::SuspendedPendingEvidence);
        }
    }

    #[test]
    fn point_of_use_binds_exact_claim_revision() {
        let claim = state();
        let request = UseRequest {
            claim_id: claim.claim_id().to_owned(),
            claim_revision: "claim-v0".to_owned(),
            scope_id: claim.scope_id().to_owned(),
            graph_revision: claim.graph_revision().to_owned(),
            observed_event_frontier: claim.event_frontier(),
            observer_level: ObserverLevel::L1HostObserved,
        };
        assert_eq!(
            claim.check_use(&request),
            Err(LifecycleError::ClaimRevisionMismatch)
        );
    }

    #[test]
    fn indeterminate_scope_cannot_be_cleared_by_ordinary_revalidation() {
        let mut claim = state();
        claim.apply_event(&event(
            "unknown-impact",
            1,
            EventKind::DependencyChanged,
            ImpactResolution::Unknown,
        )).expect("unknown impact must fail closed");
        let proof = evidence("ordinary-retest", &claim, &["p.amounts"]);

        assert_eq!(
            claim.apply_revalidation(&proof, POLICY),
            Err(LifecycleError::PredicateNotRevalidatable("p.amounts".to_owned()))
        );
        assert_eq!(claim.disposition(), ClaimDisposition::IndeterminateFailClosed);
    }

    #[test]
    fn duplicate_event_identity_is_rejected_without_advancing_frontier() {
        let mut claim = state();
        let first = event(
            "stable-event-id",
            1,
            EventKind::SourceCorrected,
            affected(&["p.amounts"]),
        );
        claim.apply_event(&first).expect("first application");

        let duplicate = event(
            "stable-event-id",
            2,
            EventKind::SourceCorrected,
            affected(&["p.provenance"]),
        );
        assert_eq!(
            claim.apply_event(&duplicate),
            Err(LifecycleError::DuplicateEvent("stable-event-id".to_owned()))
        );
        assert_eq!(claim.event_frontier(), 1);
        assert_eq!(
            claim.predicate_disposition("p.provenance"),
            Some(PredicateDisposition::Current)
        );
    }

    #[test]
    fn authority_scope_change_suspends_instead_of_ordinary_revalidation() {
        let mut claim = state();
        claim.apply_event(&event(
            "authority-scope-changed",
            1,
            EventKind::AuthorityScopeChanged,
            affected(&["p.authority"]),
        )).expect("valid authority scope change");
        let proof = evidence("routine-policy-retest", &claim, &["p.authority"]);

        assert_eq!(
            claim.apply_revalidation(&proof, POLICY),
            Err(LifecycleError::PredicateNotRevalidatable("p.authority".to_owned()))
        );
        assert_eq!(
            claim.predicate_disposition("p.authority"),
            Some(PredicateDisposition::SuspendedPendingEvidence)
        );
    }

    #[test]
    fn no_impact_event_cannot_be_used_to_mask_a_material_change() {
        let mut claim = state();
        assert_eq!(
            claim.apply_event(&event(
                "mislabelled-source-change",
                1,
                EventKind::SourceCorrected,
                ImpactResolution::NoImpact,
            )),
            Err(LifecycleError::InvalidImpactForEventKind)
        );
        assert_eq!(claim.event_frontier(), 0);
        assert_eq!(claim.disposition(), ClaimDisposition::CurrentForExactScope);
    }

    #[test]
    fn point_of_use_rejects_another_claim_identity() {
        let claim = state();
        let request = UseRequest {
            claim_id: "claim.someone-elses".to_owned(),
            claim_revision: claim.claim_revision().to_owned(),
            scope_id: claim.scope_id().to_owned(),
            graph_revision: claim.graph_revision().to_owned(),
            observed_event_frontier: claim.event_frontier(),
            observer_level: ObserverLevel::L1HostObserved,
        };
        assert_eq!(claim.check_use(&request), Err(LifecycleError::ClaimMismatch));
    }

    #[test]
    fn l0_observer_cannot_satisfy_point_of_use_policy() {
        let claim = state();
        let request = UseRequest {
            claim_id: claim.claim_id().to_owned(),
            claim_revision: claim.claim_revision().to_owned(),
            scope_id: claim.scope_id().to_owned(),
            graph_revision: claim.graph_revision().to_owned(),
            observed_event_frontier: claim.event_frontier(),
            observer_level: ObserverLevel::L0SelfReported,
        };
        assert!(matches!(
            claim.check_use(&request),
            Err(LifecycleError::InsufficientObserverLevel { .. })
        ));
    }

    #[test]
    fn event_without_owner_admission_is_rejected() {
        let mut claim = state();
        let mut change = event(
            "unadmitted-source-change",
            1,
            EventKind::SourceCorrected,
            affected(&["p.amounts"]),
        );
        change.impact_owner_authenticated = false;

        assert_eq!(
            claim.apply_event(&change),
            Err(LifecycleError::ImpactOwnerUntrusted)
        );
        assert_eq!(claim.event_frontier(), 0);
    }

    #[test]
    fn no_impact_decision_requires_owner_identity_and_digest() {
        let mut claim = state();
        let mut change = event(
            "unproven-no-impact",
            1,
            EventKind::NoImpactChange,
            ImpactResolution::NoImpact,
        );
        change.impact_owner_id.clear();

        assert_eq!(
            claim.apply_event(&change),
            Err(LifecycleError::ImpactOwnerUntrusted)
        );
        assert_eq!(claim.event_frontier(), 0);
    }

    #[test]
    fn malformed_owner_impact_digest_is_rejected() {
        let mut claim = state();
        let mut change = event(
            "malformed-impact-digest",
            1,
            EventKind::DependencyChanged,
            affected(&["p.amounts"]),
        );
        change.impact_evidence_digest = "sha256:short".to_owned();

        assert_eq!(
            claim.apply_event(&change),
            Err(LifecycleError::InvalidEvidenceDigest)
        );
        assert_eq!(claim.event_frontier(), 0);
    }

    #[test]
    fn malformed_revalidation_evidence_digest_is_rejected() {
        let mut claim = state();
        claim.apply_event(&event(
            "tool-change",
            1,
            EventKind::DependencyChanged,
            affected(&["p.amounts"]),
        )).expect("valid event");
        let mut proof = evidence("bad-proof", &claim, &["p.amounts"]);
        proof.evidence_digest = "not-a-digest".to_owned();

        assert_eq!(
            claim.apply_revalidation(&proof, POLICY),
            Err(LifecycleError::InvalidEvidenceDigest)
        );
        assert_eq!(
            claim.predicate_disposition("p.amounts"),
            Some(PredicateDisposition::RevalidationRequired)
        );
    }

    #[test]
    fn empty_impact_is_not_mistaken_for_no_impact() {
        let mut claim = state();
        assert_eq!(
            claim.apply_event(&event(
                "empty-impact",
                1,
                EventKind::DependencyChanged,
                affected(&[]),
            )),
            Err(LifecycleError::EmptyImpactSet)
        );
        assert_eq!(claim.event_frontier(), 0);
    }
}
