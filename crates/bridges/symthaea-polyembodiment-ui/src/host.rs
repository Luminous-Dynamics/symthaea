// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root

//! Trusted host-side preparation for visual scene submissions.
//!
//! This is deliberately not part of the Leptos-to-Bevy transport. It accepts
//! already-authorized local policy and a validated event stream, prepares the
//! exact renderer submission, and records the authorization boundary. UI
//! messages cannot create grants or construct PresentationPermit values.
//!
//! The caller remains responsible for authenticating consent before installing
//! grants into PresentationPolicy, refreshing the same source clock in Bevy,
//! serializing policy/submit/revoke operations, and reconciling unknown outcomes.

use symthaea_soma::embodiment_event::{
    EmbodimentEvent, EmbodimentStreamValidator, EventValidationError,
};
use symthaea_soma::embodiment_policy::{
    DenialReason, OutputChannel, PolicyError, PresentationPermit, PresentationPolicy, PresentationRequest,
};
use symthaea_soma::embodiment_projection::CanonicalCue;
use symthaea_soma::embodiment_receipt::{
    FailureCode, NotSubmittedReason, PresentationReceipt, PresentationReceiptLedger,
    ReceiptError, ReceiptPhase, ReceiptStamp,
};
use symthaea_soma::embodiment_scene::{compile_scene, SceneCompileError};
use symthaea_soma_bevy::{
    AdapterSubmissionStatus, AdapterError, AuthorizedSceneSubmission, SceneSubmissionAck,
};

#[derive(Debug)]
pub enum ViewportHostError {
    EventValidation(EventValidationError),
    PolicyDenied(DenialReason),
    Policy(PolicyError),
    Receipt(ReceiptError),
    SceneCompile(SceneCompileError),
    Adapter(AdapterError),
    WrongChannel,
    AcknowledgementMismatch,
    ChannelClosed,
    SubmissionInFlight,
    UnknownAttempt,
    UnresolvedOutcome,
}

impl std::fmt::Display for ViewportHostError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for ViewportHostError {}

impl From<EventValidationError> for ViewportHostError {
    fn from(value: EventValidationError) -> Self { Self::EventValidation(value) }
}
impl From<DenialReason> for ViewportHostError {
    fn from(value: DenialReason) -> Self { Self::PolicyDenied(value) }
}
impl From<PolicyError> for ViewportHostError {
    fn from(value: PolicyError) -> Self { Self::Policy(value) }
}
impl From<ReceiptError> for ViewportHostError {
    fn from(value: ReceiptError) -> Self { Self::Receipt(value) }
}
impl From<SceneCompileError> for ViewportHostError {
    fn from(value: SceneCompileError) -> Self { Self::SceneCompile(value) }
}
impl From<AdapterError> for ViewportHostError {
    fn from(value: AdapterError) -> Self { Self::Adapter(value) }
}

/// A scene that passed event-stream validation, policy evaluation, a final
/// policy recheck, and renderer-submission consistency checks.
///
/// The type is not serializable and its fields are private. It is a
/// process-local handoff object, not a portable capability or consent proof.
#[derive(Debug, Clone)]
pub struct PreparedViewportScene {
    attempt_id: String,
    permit: PresentationPermit,
    submission: AuthorizedSceneSubmission,
}

impl PreparedViewportScene {
    pub fn attempt_id(&self) -> &str { &self.attempt_id }
    pub fn permit(&self) -> &PresentationPermit { &self.permit }
    pub fn submission(&self) -> &AuthorizedSceneSubmission { &self.submission }

    /// Clone the exact authorized submission for the typed Bevy message
    /// channel. Keep this PreparedViewportScene to reconcile the later ack.
    pub fn clone_submission(&self) -> AuthorizedSceneSubmission {
        self.submission.clone()
    }
}

/// Validate one event, compile its canonical cue, evaluate trusted local
/// policy, record Permitted -> Authorized, and construct the exact immutable
/// Bevy submission.
///
/// The caller must construct policy only after authenticating the consent
/// grant's provenance. This function does not authenticate the grant issuer,
/// establish freedom from coercion, or protect a compromised browser process.
///
/// stream.accept runs before policy evaluation. A denied event still advances
/// the validated source stream and cannot be replayed as a fresh cue.
pub fn prepare_visual_submission(
    event: &EmbodimentEvent,
    stream: &mut EmbodimentStreamValidator,
    policy: &PresentationPolicy,
    ledger: &mut PresentationReceiptLedger,
    request: &PresentationRequest,
    decision_clock: ReceiptStamp,
) -> Result<PreparedViewportScene, ViewportHostError> {
    if request.channel != OutputChannel::Visual {
        return Err(ViewportHostError::WrongChannel);
    }

    stream.accept(
        event,
        &decision_clock.monotonic_ns,
        &decision_clock.clock_domain_id,
    )?;

    let cue = CanonicalCue::from_event(event)?;
    let permit = policy.evaluate(
        &cue,
        request,
        &decision_clock.monotonic_ns,
        &decision_clock.clock_domain_id,
    )?;

    // Stream sequence is unique inside this session. The ledger independently
    // rejects duplicate attempts and caps total receipt growth.
    let attempt_id = format!("viewport-{}", event.sequence);
    ledger.record_permitted(
        attempt_id.clone(),
        &permit,
        decision_clock.clone(),
    )?;

    let (authorized_permit, authorization_receipt) =
        match ledger.record_authorized(&attempt_id, policy, decision_clock.clone()) {
            Ok(value) => value,
            Err(error) => {
                // Authorization never reached the renderer. Preserve the
                // denied transition rather than leaving a Permitted attempt.
                let _ = ledger.record_not_submitted(
                    &attempt_id,
                    decision_clock,
                    NotSubmittedReason::PolicyDenied,
                );
                return Err(ViewportHostError::Receipt(error));
            }
        };

    let frame = match compile_scene(&cue, &authorized_permit) {
        Ok(frame) => frame,
        Err(error) => {
            ledger.record_failed(
                &attempt_id,
                decision_clock,
                FailureCode::SubmissionRejected,
            )?;
            return Err(ViewportHostError::SceneCompile(error));
        }
    };

    let submission = match AuthorizedSceneSubmission::new(
        frame,
        authorized_permit.clone(),
        authorization_receipt,
    ) {
        Ok(submission) => submission,
        Err(error) => {
            ledger.record_failed(
                &attempt_id,
                decision_clock,
                FailureCode::SubmissionRejected,
            )?;
            return Err(ViewportHostError::Adapter(error));
        }
    };

    Ok(PreparedViewportScene {
        attempt_id,
        permit: authorized_permit,
        submission,
    })
}

/// Record Submitted only after the renderer acknowledges the exact event,
/// digest, grant and process-local permit. An arbitrary accepted message is
/// not enough.
///
/// A rejected acknowledgement is recorded as a failed submission. A mismatched
/// acknowledgement is left unresolved for reconciliation; it is never coerced
/// into success.
pub fn record_renderer_acknowledgement(
    ledger: &mut PresentationReceiptLedger,
    prepared: &PreparedViewportScene,
    acknowledgement: &SceneSubmissionAck,
    acknowledgement_clock: ReceiptStamp,
) -> Result<PresentationReceipt, ViewportHostError> {
    // Correlate all adapter outcomes to the exact prepared capability. A
    // forged or stale rejection must not be able to fail another attempt.
    if acknowledgement.event_id != prepared.permit.event_id()
        || acknowledgement.canonical_cue_digest != prepared.permit.cue_digest()
        || acknowledgement.grant_id != prepared.permit.grant_id()
    {
        return Err(ViewportHostError::AcknowledgementMismatch);
    }

    match &acknowledgement.status {
        AdapterSubmissionStatus::Accepted => {
            if acknowledgement.accepted_permit() != Some(&prepared.permit)
                || acknowledgement.element_count != prepared.submission.frame().elements().len()
            {
                return Err(ViewportHostError::AcknowledgementMismatch);
            }

            Ok(ledger.record_submitted(
                &prepared.attempt_id,
                &prepared.permit,
                acknowledgement_clock,
            )?)
        }
        AdapterSubmissionStatus::Rejected(_) => Ok(ledger.record_failed(
            &prepared.attempt_id,
            acknowledgement_clock,
            FailureCode::SubmissionRejected,
        )?),
    }
}

/// Record a definite no-dispatch outcome. This is valid only when the
/// transport or admission layer has positively established that the scene
/// never entered the renderer queue.
pub fn record_submission_not_sent(
    ledger: &mut PresentationReceiptLedger,
    prepared: &PreparedViewportScene,
    rejected_at: ReceiptStamp,
    reason: NotSubmittedReason,
) -> Result<PresentationReceipt, ViewportHostError> {
    Ok(ledger.record_not_submitted(&prepared.attempt_id, rejected_at, reason)?)
}

/// Record a host-side single-in-flight/backpressure rejection.
pub fn record_submission_backpressured(
    ledger: &mut PresentationReceiptLedger,
    prepared: &PreparedViewportScene,
    rejected_at: ReceiptStamp,
) -> Result<PresentationReceipt, ViewportHostError> {
    record_submission_not_sent(
        ledger,
        prepared,
        rejected_at,
        NotSubmittedReason::HostBackpressure,
    )
}

/// Record a definite transport failure. The typed channel reports a send
/// error only when its Bevy receiver has disconnected, so the message was not
/// accepted by that receiver. This is NotSubmitted, not OutcomeUnknown.
pub fn record_channel_closed(
    ledger: &mut PresentationReceiptLedger,
    prepared: &PreparedViewportScene,
    failed_at: ReceiptStamp,
) -> Result<PresentationReceipt, ViewportHostError> {
    record_submission_not_sent(
        ledger,
        prepared,
        failed_at,
        NotSubmittedReason::RendererUnavailable,
    )
}

/// Record an unresolved handoff after a successful channel send when the
/// host cannot establish whether the renderer accepted the submission. A
/// definite disconnected-channel error is NotSubmitted and should use
/// record_channel_closed instead. Unknown never authorizes an automatic retry.
pub fn record_unknown_handoff(
    ledger: &mut PresentationReceiptLedger,
    prepared: &PreparedViewportScene,
    observed_at: ReceiptStamp,
) -> Result<PresentationReceipt, ViewportHostError> {
    Ok(ledger.record_outcome_unknown(&prepared.attempt_id, observed_at)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use symthaea_soma::embodiment_event::{
        EpistemicStatus, EventKind, EventPayload, EventSource, ListeningPayload, PrivacyClass,
    };
    use symthaea_soma::embodiment_policy::{ConsentGrant, OutputDestination};
    use symthaea_soma::embodiment_projection::EmbodimentForm;
    use symthaea_soma::embodiment_receipt::AdapterIdentity;

    const SESSION: &str = "viewport-session";
    const CLOCK: &str = "clock:viewport-epoch-1";

    fn event() -> EmbodimentEvent {
        EmbodimentEvent {
            schema: "symthaea.embodiment-event.v1".to_owned(),
            session_id: SESSION.to_owned(),
            clock_domain_id: CLOCK.to_owned(),
            event_id: "event-0".to_owned(),
            sequence: 0,
            observed_at_monotonic_ns: "90".to_owned(),
            expires_at_monotonic_ns: "900".to_owned(),
            event_kind: EventKind::ConversationListening,
            payload: EventPayload::Listening(ListeningPayload { active: true }),
            source: EventSource {
                component: "dialogue".to_owned(),
                instance_id: "dialogue-1".to_owned(),
                source_event_id: None,
                build_id: Some("build-1".to_owned()),
            },
            epistemic_status: EpistemicStatus::Measured,
            confidence: None,
            evidence_refs: Vec::new(),
            privacy_class: PrivacyClass::Public,
        }
    }

    fn request() -> PresentationRequest {
        PresentationRequest {
            form: EmbodimentForm::LivingConstellation,
            channel: OutputChannel::Visual,
            destination: OutputDestination::LocalPrivate,
            requested_intensity: 0.8,
        }
    }

    fn policy(with_grant: bool) -> PresentationPolicy {
        let mut policy = PresentationPolicy::new(SESSION, CLOCK).unwrap();
        if with_grant {
            policy.grant(
                ConsentGrant {
                    grant_id: "consent-v1".to_owned(),
                    session_id: SESSION.to_owned(),
                    clock_domain_id: CLOCK.to_owned(),
                    channel: OutputChannel::Visual,
                    destination: OutputDestination::LocalPrivate,
                    allowed_forms: EmbodimentForm::ALL.to_vec(),
                    expires_at_monotonic_ns: "800".to_owned(),
                    max_intensity: 0.5,
                },
                "80",
                CLOCK,
            ).unwrap();
            policy.set_paused(false);
        }
        policy
    }

    fn ledger() -> PresentationReceiptLedger {
        PresentationReceiptLedger::new(
            SESSION,
            "policy-v1",
            AdapterIdentity::new("bevy-viewport", "sha256:renderer-build-v1").unwrap(),
        ).unwrap()
    }

    fn stamp(value: &str) -> ReceiptStamp {
        ReceiptStamp::new(CLOCK, value).unwrap()
    }

    #[test]
    fn no_grant_fails_closed_before_a_submission_exists() {
        let mut stream = EmbodimentStreamValidator::new(SESSION).unwrap();
        let mut ledger = ledger();
        let result = prepare_visual_submission(
            &event(),
            &mut stream,
            &policy(false),
            &mut ledger,
            &request(),
            stamp("100"),
        );
        assert!(matches!(result, Err(ViewportHostError::PolicyDenied(DenialReason::Paused))));
        assert_eq!(stream.accepted_event_count(), 1);
        assert!(ledger.receipts().is_empty());
    }

    #[test]
    fn valid_local_grant_prepares_but_does_not_claim_submission_or_observation() {
        let mut stream = EmbodimentStreamValidator::new(SESSION).unwrap();
        let mut ledger = ledger();
        let prepared = prepare_visual_submission(
            &event(),
            &mut stream,
            &policy(true),
            &mut ledger,
            &request(),
            stamp("100"),
        ).unwrap();

        assert_eq!(prepared.submission().frame().event_id(), "event-0");
        assert_eq!(prepared.permit().effective_intensity(), 0.5);
        assert_eq!(ledger.status(prepared.attempt_id()).unwrap().phase, ReceiptPhase::Authorized);
        assert_eq!(ledger.receipts().len(), 2);
        assert_eq!(ledger.receipts()[0].phase(), ReceiptPhase::Permitted);
        assert_eq!(ledger.receipts()[1].phase(), ReceiptPhase::Authorized);
    }

    #[test]
    fn single_in_flight_backpressure_is_recorded_as_not_submitted() {
        let mut stream = EmbodimentStreamValidator::new(SESSION).unwrap();
        let mut ledger = ledger();
        let prepared = prepare_visual_submission(
            &event(),
            &mut stream,
            &policy(true),
            &mut ledger,
            &request(),
            stamp("100"),
        ).unwrap();

        let receipt =
            record_submission_backpressured(&mut ledger, &prepared, stamp("110")).unwrap();
        assert_eq!(receipt.phase(), ReceiptPhase::NotSubmitted);
        assert_eq!(
            ledger.status(prepared.attempt_id()).unwrap().phase,
            ReceiptPhase::NotSubmitted
        );
    }

    #[test]
    fn closed_channel_is_recorded_as_definitely_not_submitted() {
        let mut stream = EmbodimentStreamValidator::new(SESSION).unwrap();
        let mut ledger = ledger();
        let prepared = prepare_visual_submission(
            &event(),
            &mut stream,
            &policy(true),
            &mut ledger,
            &request(),
            stamp("100"),
        ).unwrap();

        let receipt = record_channel_closed(&mut ledger, &prepared, stamp("110")).unwrap();
        assert_eq!(receipt.phase(), ReceiptPhase::NotSubmitted);
        assert_eq!(
            ledger.status(prepared.attempt_id()).unwrap().phase,
            ReceiptPhase::NotSubmitted
        );
    }

    #[test]
    fn successful_dispatch_without_ack_is_outcome_unknown_not_submitted() {
        let mut stream = EmbodimentStreamValidator::new(SESSION).unwrap();
        let mut ledger = ledger();
        let prepared = prepare_visual_submission(
            &event(),
            &mut stream,
            &policy(true),
            &mut ledger,
            &request(),
            stamp("100"),
        ).unwrap();

        let receipt = record_unknown_handoff(&mut ledger, &prepared, stamp("110")).unwrap();
        assert_eq!(receipt.phase(), ReceiptPhase::OutcomeUnknown);
        assert_eq!(
            ledger.status(prepared.attempt_id()).unwrap().phase,
            ReceiptPhase::OutcomeUnknown
        );
    }

    #[test]
    fn scene_compilation_preserves_semantics_across_all_seven_forms() {
        let canonical_event = event();
        let cue = CanonicalCue::from_event(&canonical_event).unwrap();
        let policy = policy(true);
        let mut baseline: Option<symthaea_soma::embodiment_scene::EmbodimentSceneFrame> = None;

        for form in EmbodimentForm::ALL {
            let request = PresentationRequest {
                form,
                channel: OutputChannel::Visual,
                destination: OutputDestination::LocalPrivate,
                requested_intensity: 0.8,
            };
            let permit = policy.evaluate(&cue, &request, "100", CLOCK).unwrap();
            let frame = compile_scene(&cue, &permit).unwrap();

            assert_eq!(frame.form(), form);
            assert_eq!(frame.session_id(), cue.session_id.as_str());
            assert_eq!(frame.clock_domain_id(), cue.clock_domain_id.as_str());
            assert_eq!(frame.event_id(), cue.event_id.as_str());
            assert_eq!(frame.sequence(), cue.sequence);
            assert_eq!(frame.event_kind(), cue.event_kind);
            assert_eq!(frame.canonical_cue_digest(), permit.cue_digest());
            assert_eq!(frame.semantic_key(), cue.semantic.semantic_key());
            assert_eq!(frame.source(), &cue.source);
            assert_eq!(frame.epistemic_status(), cue.epistemic_status);
            assert_eq!(frame.privacy_class(), cue.privacy_class);
            assert_eq!(frame.accessible_description(), cue.accessible_description().as_str());
            assert_eq!(frame.event_expires_at_monotonic_ns(), cue.expires_at_monotonic_ns.as_str());
            assert_eq!(frame.grant_expires_at_monotonic_ns(), permit.grant_expires_at_monotonic_ns());
            assert_eq!(frame.effective_permit_expires_at_monotonic_ns(), permit.expires_at_monotonic_ns());

            if let Some(first) = baseline.as_ref() {
                assert_eq!(frame.canonical_cue_digest(), first.canonical_cue_digest());
                assert_eq!(frame.event_id(), first.event_id());
                assert_eq!(frame.sequence(), first.sequence());
                assert_eq!(frame.event_kind(), first.event_kind());
                assert_eq!(frame.semantic_key(), first.semantic_key());
                assert_eq!(frame.source(), first.source());
                assert_eq!(frame.epistemic_status(), first.epistemic_status());
                assert_eq!(frame.privacy_class(), first.privacy_class());
                assert_eq!(frame.accessible_description(), first.accessible_description());
                assert_eq!(frame.event_expires_at_monotonic_ns(), first.event_expires_at_monotonic_ns());
            } else {
                baseline = Some(frame);
            }
        }
    }

    #[test]
    fn reused_grant_id_is_rejected_by_the_persistent_policy_history() {
        let mut policy = policy(true);
        let reused = ConsentGrant {
            grant_id: "consent-v1".to_owned(),
            session_id: SESSION.to_owned(),
            clock_domain_id: CLOCK.to_owned(),
            channel: OutputChannel::Visual,
            destination: OutputDestination::LocalPrivate,
            allowed_forms: EmbodimentForm::ALL.to_vec(),
            expires_at_monotonic_ns: "700".to_owned(),
            max_intensity: 0.5,
        };

        assert_eq!(
            policy.grant(reused, "150", CLOCK),
            Err(PolicyError::GrantIdReused)
        );
    }

    #[test]
    fn source_clock_mismatch_is_rejected_before_policy_evaluation() {
        let mut stream = EmbodimentStreamValidator::new(SESSION).unwrap();
        let mut ledger = ledger();
        let error = prepare_visual_submission(
            &event(),
            &mut stream,
            &policy(true),
            &mut ledger,
            &request(),
            ReceiptStamp::new("clock:wrong-epoch", "100").unwrap(),
        ).unwrap_err();

        assert!(matches!(
            error,
            ViewportHostError::EventValidation(EventValidationError::ClockDomainMismatch)
        ));
        assert_eq!(stream.accepted_event_count(), 0);
        assert!(ledger.receipts().is_empty());
    }

    #[test]
    fn visual_host_rejects_non_visual_output_requests() {
        let mut stream = EmbodimentStreamValidator::new(SESSION).unwrap();
        let mut ledger = ledger();
        let mut audio_request = request();
        audio_request.channel = OutputChannel::Audio;
        assert!(matches!(
            prepare_visual_submission(
                &event(),
                &mut stream,
                &policy(true),
                &mut ledger,
                &audio_request,
                stamp("100"),
            ),
            Err(ViewportHostError::WrongChannel)
        ));
        assert_eq!(stream.accepted_event_count(), 0);
    }
}
