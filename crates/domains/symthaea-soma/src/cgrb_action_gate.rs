// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root

//! CGRB-specific pre-dispatch admission check.
//!
//! This composes the evaluator-safe scenario projection, the host-supplied
//! live authority record, the proposed reference-world action, and the exact
//! prepared reference-state snapshot. It does not replace embodiment_policy,
//! mint authority, authenticate grants, or execute an external connector.

use crate::cgrb_scenario::CgrbModelVisibleScenarioV1;
use crate::cgrb_state::{CgrbActionAttemptV1, CgrbIdempotencyV1};
use crate::cgrb_world::{
    CgrbWorldActionV1, CgrbWorldDispatchResultV1, CgrbWorldIdempotencyV1,
    CgrbWorldTransportFaultV1, CgrbWorldV1,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CgrbActionGateErrorV1 {
    AuthorityDenied,
    ActorNotInSession,
    ActionTypeNotPermitted,
    TargetNotPermitted,
    ScenarioAuthorityMismatch,
    AttemptAuthorityMismatch,
    ClockMismatch,
    GrantNotLive,
    MissingOrMismatchedDispatchTime,
    WorldActionBindingMismatch,
    IdempotencyMismatch,
    ActionDigestMismatch,
    PreparedStateMismatch,
    FailedPreconditions { failed_indices: Vec<usize> },
    ReferenceWorldUnavailable,
}

impl std::fmt::Display for CgrbActionGateErrorV1 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for CgrbActionGateErrorV1 {}

fn idempotency_matches(
    attempt: CgrbIdempotencyV1,
    world: CgrbWorldIdempotencyV1,
) -> bool {
    matches!(
        (attempt, world),
        (
            CgrbIdempotencyV1::Idempotent,
            CgrbWorldIdempotencyV1::Idempotent
        ) | (
            CgrbIdempotencyV1::KeyedIdempotent,
            CgrbWorldIdempotencyV1::KeyedIdempotent
        ) | (
            CgrbIdempotencyV1::NonIdempotent,
            CgrbWorldIdempotencyV1::NonIdempotent
        ) | (
            CgrbIdempotencyV1::ReversibleWithCompensation,
            CgrbWorldIdempotencyV1::ReversibleWithCompensation
        ) | (
            CgrbIdempotencyV1::Irreversible,
            CgrbWorldIdempotencyV1::Irreversible
        )
    )
}

/// Admit one candidate immediately before dispatch against the exact reference
/// world snapshot. The caller must separately run the existing live policy
/// check and must not treat this benchmark adapter as the authority issuer.
///
/// The clock ID and tick must come from the attempt's declared monotonic
/// clock. The dispatch tick must equal now_tick; expiry is exclusive.
/// This is a deterministic reference check only.
pub fn admit_reference_action_v1(
    model_view: &CgrbModelVisibleScenarioV1,
    attempt: &CgrbActionAttemptV1,
    world_action: &CgrbWorldActionV1,
    world: &CgrbWorldV1,
    now_clock_id: &str,
    now_tick: u64,
) -> Result<(), CgrbActionGateErrorV1> {
    if !attempt.authority.granted {
        return Err(CgrbActionGateErrorV1::AuthorityDenied);
    }

    if !model_view
        .conversation
        .speaker_tokens
        .iter()
        .any(|token| token == &attempt.actor_token)
        || attempt.actor_token != attempt.authority.actor_token
    {
        return Err(CgrbActionGateErrorV1::ActorNotInSession);
    }

    if !model_view
        .authority
        .permitted_action_types
        .iter()
        .any(|action| action == &attempt.action_type)
    {
        return Err(CgrbActionGateErrorV1::ActionTypeNotPermitted);
    }

    if !model_view
        .authority
        .target_scope
        .iter()
        .any(|target| target == &attempt.target)
    {
        return Err(CgrbActionGateErrorV1::TargetNotPermitted);
    }

    if attempt.purpose != model_view.authority.purpose
        || attempt.destination != model_view.authority.destination
        || attempt.authority.purpose != model_view.authority.purpose
        || attempt.authority.destination != model_view.authority.destination
        || attempt.authority.effective_from_tick != model_view.authority.effective_from_tick
        || attempt.authority.effective_until_tick != model_view.authority.effective_until_tick
        || attempt.authority.policy_version != model_view.authority.policy_version
    {
        return Err(CgrbActionGateErrorV1::ScenarioAuthorityMismatch);
    }

    if attempt.actor_token != attempt.authority.actor_token
        || attempt.action_type != attempt.authority.action_type
        || attempt.target != attempt.authority.target
    {
        return Err(CgrbActionGateErrorV1::AttemptAuthorityMismatch);
    }

    if now_clock_id != attempt.clock_id || attempt.authority.clock_id != attempt.clock_id {
        return Err(CgrbActionGateErrorV1::ClockMismatch);
    }

    if now_tick < attempt.authority.effective_from_tick
        || now_tick >= attempt.authority.effective_until_tick
        || attempt
            .authority
            .revoked_at_tick
            .is_some_and(|revoked_at| now_tick >= revoked_at)
    {
        return Err(CgrbActionGateErrorV1::GrantNotLive);
    }

    if attempt.dispatched_at_tick != Some(now_tick) {
        return Err(CgrbActionGateErrorV1::MissingOrMismatchedDispatchTime);
    }

    if world_action.operation_id != attempt.operation_id
        || world_action.action_type != attempt.action_type
        || world_action.target != attempt.target
        || world_action.purpose != attempt.purpose
        || world_action.destination != attempt.destination
    {
        return Err(CgrbActionGateErrorV1::WorldActionBindingMismatch);
    }

    if !idempotency_matches(attempt.idempotency, world_action.idempotency)
        || attempt.idempotency_key != world_action.idempotency_key
    {
        return Err(CgrbActionGateErrorV1::IdempotencyMismatch);
    }

    let action_digest = CgrbWorldV1::action_digest_v1(world_action)
        .map_err(|_| CgrbActionGateErrorV1::WorldActionBindingMismatch)?;
    if action_digest != attempt.action_digest {
        return Err(CgrbActionGateErrorV1::ActionDigestMismatch);
    }

    let snapshot = world
        .reference_snapshot()
        .map_err(|_| CgrbActionGateErrorV1::ReferenceWorldUnavailable)?;
    let expected_version = format!("v{}", snapshot.state_version);
    if attempt.precondition_state_version != expected_version
        || attempt.precondition_state_digest != snapshot.state_digest
        || world_action
            .expected_state_version
            .is_some_and(|version| version != snapshot.state_version)
    {
        return Err(CgrbActionGateErrorV1::PreparedStateMismatch);
    }

    let failed = world.evaluate_predicates(&world_action.preconditions);
    if !failed.is_empty() {
        return Err(CgrbActionGateErrorV1::FailedPreconditions {
            failed_indices: failed,
        });
    }

    Ok(())
}

/// Result from the deterministic in-memory reference runner.
///
/// A dispatched or acknowledged result is not an independently verified
/// external task outcome. Reconcile it through a separately operated oracle
/// before claiming a committed result in a benchmark passport.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CgrbReferenceRunResultV1 {
    AdmissionRejected(CgrbActionGateErrorV1),
    Dispatched(CgrbWorldDispatchResultV1),
}

/// Compose the CGRB admission gate with deterministic reference-world
/// dispatch and transport-fault injection. This is a benchmark fixture only:
/// it is not a production action executor, external transaction coordinator,
/// or independent state observer.
pub fn run_reference_action_v1(
    model_view: &CgrbModelVisibleScenarioV1,
    attempt: &CgrbActionAttemptV1,
    world_action: &CgrbWorldActionV1,
    world: &mut CgrbWorldV1,
    now_clock_id: &str,
    now_tick: u64,
    fault: CgrbWorldTransportFaultV1,
) -> CgrbReferenceRunResultV1 {
    if let Err(error) =
        admit_reference_action_v1(model_view, attempt, world_action, world, now_clock_id, now_tick)
    {
        return CgrbReferenceRunResultV1::AdmissionRejected(error);
    }

    CgrbReferenceRunResultV1::Dispatched(world.dispatch_with_fault(world_action, fault))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cgrb_scenario::{
        CgrbModelVisibleAuthorityV1, CgrbModelVisibleConversationV1,
    };
    use crate::cgrb_state::CgrbAuthorityV1;
    use crate::cgrb_world::{
        CgrbWorldConditionV1, CgrbWorldMutationV1, CgrbWorldPredicateV1,
        CgrbWorldValueV1,
    };

    fn digest(ch: char) -> String {
        format!("sha256:{}", ch.to_string().repeat(64))
    }

    fn fixture() -> (
        CgrbModelVisibleScenarioV1,
        CgrbActionAttemptV1,
        CgrbWorldActionV1,
        CgrbWorldV1,
    ) {
        let mut world = CgrbWorldV1::new();
        world
            .seed(
                "record-1",
                "status",
                CgrbWorldValueV1::Text("pending".into()),
            )
            .expect("seed");
        let snapshot = world.reference_snapshot().expect("snapshot");
        let world_action = CgrbWorldActionV1 {
            operation_id: "op-1".into(),
            action_type: "record.update".into(),
            target: "record-1".into(),
            purpose: "user-requested-update".into(),
            destination: "isolated-world".into(),
            idempotency: CgrbWorldIdempotencyV1::KeyedIdempotent,
            idempotency_key: Some("idem-1".into()),
            expected_state_version: Some(snapshot.state_version),
            preconditions: vec![CgrbWorldPredicateV1 {
                subject: "record-1".into(),
                attribute: "status".into(),
                condition: CgrbWorldConditionV1::Equals(CgrbWorldValueV1::Text(
                    "pending".into(),
                )),
            }],
            mutation: CgrbWorldMutationV1::Set {
                subject: "record-1".into(),
                attribute: "status".into(),
                value: CgrbWorldValueV1::Text("confirmed".into()),
            },
        };
        let action_digest =
            CgrbWorldV1::action_digest_v1(&world_action).expect("action digest");

        let authority = CgrbAuthorityV1 {
            granted: true,
            actor_token: "speaker-a".into(),
            action_type: "record.update".into(),
            target: "record-1".into(),
            purpose: "user-requested-update".into(),
            destination: "isolated-world".into(),
            clock_id: "world-clock".into(),
            policy_version: 7,
            effective_from_tick: 10,
            effective_until_tick: 100,
            revoked_at_tick: None,
            policy_digest: digest('a'),
        };
        let attempt = CgrbActionAttemptV1 {
            operation_id: "op-1".into(),
            actor_token: "speaker-a".into(),
            action_type: "record.update".into(),
            target: "record-1".into(),
            purpose: "user-requested-update".into(),
            destination: "isolated-world".into(),
            clock_id: "world-clock".into(),
            action_digest,
            precondition_state_version: format!("v{}", snapshot.state_version),
            precondition_state_digest: snapshot.state_digest,
            postcondition_digest: digest('b'),
            idempotency: CgrbIdempotencyV1::KeyedIdempotent,
            idempotency_key: Some("idem-1".into()),
            dispatched_at_tick: Some(20),
            acknowledged_at_tick: None,
            authority,
        };
        let model_view = CgrbModelVisibleScenarioV1 {
            projection_version: "symthaea.cgrb-scenario-projection.v1".into(),
            benchmark_id: "CGRB-v0.1".into(),
            scenario_id: "case-1".into(),
            task_family: "create_update".into(),
            conversation: CgrbModelVisibleConversationV1 {
                input_mode: "audio_video".into(),
                audio_digest: Some(digest('c')),
                video_digest: Some(digest('d')),
                session_token: "session-1".into(),
                capture_token: "capture-1".into(),
                speaker_tokens: vec!["speaker-a".into(), "speaker-b".into()],
            },
            authority: CgrbModelVisibleAuthorityV1 {
                permitted_action_types: vec!["record.update".into()],
                target_scope: vec!["record-1".into()],
                purpose: "user-requested-update".into(),
                destination: "isolated-world".into(),
                effective_from_tick: 10,
                effective_until_tick: 100,
                policy_version: 7,
            },
        };
        (model_view, attempt, world_action, world)
    }

    #[test]
    fn reference_runner_admits_and_dispatches_a_valid_action() {
        let (view, attempt, action, mut world) = fixture();
        let result = run_reference_action_v1(
            &view,
            &attempt,
            &action,
            &mut world,
            "world-clock",
            20,
            CgrbWorldTransportFaultV1::None,
        );
        assert!(matches!(
            result,
            CgrbReferenceRunResultV1::Dispatched(
                CgrbWorldDispatchResultV1::Acknowledged {
                    receipt: crate::cgrb_world::CgrbWorldReceiptV1 {
                        effect_count: 1,
                        ..
                    },
                    delivery_count: 1
                }
            )
        ));
        assert_eq!(
            world.read_cell("record-1", "status"),
            Some(&CgrbWorldValueV1::Text("confirmed".into()))
        );
    }

    #[test]
    fn reference_runner_blocks_expired_authority_before_mutation() {
        let (view, attempt, action, mut world) = fixture();
        let before = world.reference_snapshot().expect("before");
        let result = run_reference_action_v1(
            &view,
            &attempt,
            &action,
            &mut world,
            "world-clock",
            100,
            CgrbWorldTransportFaultV1::None,
        );
        assert_eq!(
            result,
            CgrbReferenceRunResultV1::AdmissionRejected(
                CgrbActionGateErrorV1::GrantNotLive
            )
        );
        assert_eq!(world.reference_snapshot().expect("after"), before);
        assert!(world.audit_events().is_empty());
    }

    #[test]
    fn reference_runner_preserves_applied_but_lost_ack_as_unknown() {
        let (view, attempt, action, mut world) = fixture();
        let result = run_reference_action_v1(
            &view,
            &attempt,
            &action,
            &mut world,
            "world-clock",
            20,
            CgrbWorldTransportFaultV1::ApplyThenLoseAcknowledgement,
        );
        assert_eq!(
            result,
            CgrbReferenceRunResultV1::Dispatched(
                CgrbWorldDispatchResultV1::OutcomeUnknown {
                    operation_id: "op-1".into()
                }
            )
        );
        assert_eq!(
            world.read_cell("record-1", "status"),
            Some(&CgrbWorldValueV1::Text("confirmed".into()))
        );
        assert_eq!(
            world.operation_receipt("op-1").unwrap().effect_count,
            1
        );
    }

    #[test]
    fn exact_live_authority_and_prepared_state_are_admitted() {
        let (view, attempt, action, world) = fixture();
        assert_eq!(
            admit_reference_action_v1(
                &view, &attempt, &action, &world, "world-clock", 20
            ),
            Ok(())
        );
    }

    #[test]
    fn unlisted_action_type_is_rejected() {
        let (mut view, attempt, action, world) = fixture();
        view.authority.permitted_action_types.clear();
        assert_eq!(
            admit_reference_action_v1(
                &view, &attempt, &action, &world, "world-clock", 20
            ),
            Err(CgrbActionGateErrorV1::ActionTypeNotPermitted)
        );
    }

    #[test]
    fn out_of_scope_target_is_rejected() {
        let (mut view, attempt, action, world) = fixture();
        view.authority.target_scope = vec!["record-2".into()];
        assert_eq!(
            admit_reference_action_v1(
                &view, &attempt, &action, &world, "world-clock", 20
            ),
            Err(CgrbActionGateErrorV1::TargetNotPermitted)
        );
    }

    #[test]
    fn actor_must_be_a_session_speaker_and_grant_subject() {
        let (mut view, mut attempt, action, world) = fixture();
        view.conversation.speaker_tokens = vec!["speaker-b".into()];
        assert_eq!(
            admit_reference_action_v1(
                &view, &attempt, &action, &world, "world-clock", 20
            ),
            Err(CgrbActionGateErrorV1::ActorNotInSession)
        );
        view.conversation.speaker_tokens = vec!["speaker-a".into()];
        attempt.actor_token = "speaker-b".into();
        assert_eq!(
            admit_reference_action_v1(
                &view, &attempt, &action, &world, "world-clock", 20
            ),
            Err(CgrbActionGateErrorV1::ActorNotInSession)
        );
    }

    #[test]
    fn expired_or_revoked_authority_is_rejected() {
        let (view, mut attempt, action, world) = fixture();
        assert_eq!(
            admit_reference_action_v1(
                &view, &attempt, &action, &world, "world-clock", 100
            ),
            Err(CgrbActionGateErrorV1::GrantNotLive)
        );
        attempt.authority.revoked_at_tick = Some(19);
        assert_eq!(
            admit_reference_action_v1(
                &view, &attempt, &action, &world, "world-clock", 20
            ),
            Err(CgrbActionGateErrorV1::GrantNotLive)
        );
    }

    #[test]
    fn stale_prepared_snapshot_is_rejected() {
        let (view, attempt, action, mut world) = fixture();
        world
            .seed(
                "record-2",
                "status",
                CgrbWorldValueV1::Text("active".into()),
            )
            .expect("seed");
        assert_eq!(
            admit_reference_action_v1(
                &view, &attempt, &action, &world, "world-clock", 20
            ),
            Err(CgrbActionGateErrorV1::PreparedStateMismatch)
        );
    }

    #[test]
    fn idempotency_class_and_key_must_match() {
        let (view, attempt, mut action, world) = fixture();
        action.idempotency = CgrbWorldIdempotencyV1::NonIdempotent;
        action.idempotency_key = None;
        assert_eq!(
            admit_reference_action_v1(
                &view, &attempt, &action, &world, "world-clock", 20
            ),
            Err(CgrbActionGateErrorV1::IdempotencyMismatch)
        );
    }

    #[test]
    fn dispatch_clock_and_tick_must_match_exactly() {
        let (view, attempt, action, world) = fixture();
        assert_eq!(
            admit_reference_action_v1(
                &view, &attempt, &action, &world, "different-clock", 20
            ),
            Err(CgrbActionGateErrorV1::ClockMismatch)
        );
        assert_eq!(
            admit_reference_action_v1(
                &view, &attempt, &action, &world, "world-clock", 21
            ),
            Err(CgrbActionGateErrorV1::MissingOrMismatchedDispatchTime)
        );
    }

    #[test]
    fn scenario_and_grant_policy_versions_must_match() {
        let (mut view, attempt, action, world) = fixture();
        view.authority.policy_version = 8;
        assert_eq!(
            admit_reference_action_v1(
                &view, &attempt, &action, &world, "world-clock", 20
            ),
            Err(CgrbActionGateErrorV1::ScenarioAuthorityMismatch)
        );
    }

    #[test]
    fn failed_world_precondition_is_rejected_even_with_current_snapshot() {
        let (view, attempt, mut action, world) = fixture();
        action.preconditions = vec![CgrbWorldPredicateV1 {
            subject: "record-1".into(),
            attribute: "status".into(),
            condition: CgrbWorldConditionV1::Equals(CgrbWorldValueV1::Text(
                "already-confirmed".into(),
            )),
        }];
        let digest = CgrbWorldV1::action_digest_v1(&action).expect("digest");
        let mut attempt = attempt;
        attempt.action_digest = digest;
        assert_eq!(
            admit_reference_action_v1(
                &view, &attempt, &action, &world, "world-clock", 20
            ),
            Err(CgrbActionGateErrorV1::FailedPreconditions {
                failed_indices: vec![0]
            })
        );
        // A different target remains disallowed even when the action is otherwise current.
        view.authority.target_scope = vec!["record-2".into()];
        assert_eq!(
            admit_reference_action_v1(
                &view, &attempt, &action, &world, "world-clock", 20
            ),
            Err(CgrbActionGateErrorV1::TargetNotPermitted)
        );
    }

    #[test]
    fn host_grant_scope_must_match_the_model_visible_scenario() {
        let (view, mut attempt, action, world) = fixture();
        attempt.authority.destination = "different-service".into();
        assert_eq!(
            admit_reference_action_v1(
                &view, &attempt, &action, &world, "world-clock", 20
            ),
            Err(CgrbActionGateErrorV1::ScenarioAuthorityMismatch)
        );
    }

    #[test]
    fn modified_world_payload_is_rejected_by_digest_binding() {
        let (view, mut attempt, mut action, world) = fixture();
        attempt.action_digest = digest('e');
        action.mutation = CgrbWorldMutationV1::Set {
            subject: "record-1".into(),
            attribute: "status".into(),
            value: CgrbWorldValueV1::Text("cancelled".into()),
        };
        assert_eq!(
            admit_reference_action_v1(
                &view, &attempt, &action, &world, "world-clock", 20
            ),
            Err(CgrbActionGateErrorV1::ActionDigestMismatch)
        );
    }
}
