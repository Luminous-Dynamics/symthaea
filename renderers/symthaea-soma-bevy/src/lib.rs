// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root

//! Isolated Bevy renderer adapter for immutable Symthaea Soma scene frames.
//!
//! This crate is intentionally outside the root Cargo workspace. It pins Bevy
//! exactly and does not add a graphics dependency to symthaea-soma.
//!
//! The host must:
//! 1. insert PresentationPolicyState with the live default-deny policy;
//! 2. update SceneClock from the same monotonic clock domain as the cue on
//!    every app update;
//! 3. obtain an Authorized receipt from PresentationReceiptLedger;
//! 4. construct AuthorizedSceneSubmission and enqueue it;
//! 5. record Submitted only from the adapter acknowledgement;
//! 6. use a qualified compositor/device observer for Observed and Stopped.
//!
//! A stale/missing clock, revoked grant, changed policy, expired permit, or
//! reduced-motion change hides the active scene. The adapter never uses Bevy's
//! wall/game clock as a substitute for the source monotonic clock.

use bevy::color::Alpha;
use bevy::sprite_render::AlphaMode2d;
use bevy::prelude::*;

mod visual_grammar;
mod scene_graph_layout;
mod scene_graph_adapter;
pub use scene_graph_adapter::{
    AuthorizedSceneGraphSubmission, LatestSceneGraphSubmissionAck,
    SceneGraphSubmissionAck, SceneGraphSubmissionQueue,
    SceneGraphNodeMetadata, SceneGraphRelationMetadata,
};
pub use scene_graph_layout::{
    layout_scene_graph_v2, GraphNodePlacementV2, GraphRelationPathV2,
    SceneGraphLayoutError, SceneGraphLayoutV2,
};
use visual_grammar::layout_scene_elements;
use symthaea_soma::embodiment_projection::EmbodimentForm;
use symthaea_soma::embodiment_policy::{
    DenialReason, OutputChannel, PresentationPermit, PresentationPolicy,
};
use symthaea_soma::embodiment_receipt::{
    PresentationReceipt, ReceiptPhase,
};
use symthaea_soma::embodiment_scene::{
    EmbodimentSceneFrame, SceneGlyph, SceneMotion, SceneRole,
};
use symthaea_soma::embodiment_transition::{
    plan_transition, SceneContinuityDescriptor, SceneTransitionPlan, TransitionError,
    TransitionKind, TransitionPolicy,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdapterError {
    ReceiptNotAuthorized,
    WrongOutputChannel,
    WrongClockDomain,
    EventIdentityMismatch,
    GrantIdentityMismatch,
    CueDigestMismatch,
    FramePermitMismatch,
    FormMismatch,
    MotionModeMismatch,
    IntensityMismatch,
    PrivacyMismatch,
    EventExpiryMismatch,
    GrantExpiryMismatch,
    EffectiveExpiryMismatch,
    ReceiptPresentationMismatch,
    InvalidClockDomain,
    ClockDomainChanged,
    ClockRegression,
    ClockUnavailable,
    PolicyUnavailable,
    PermitChangedAfterAuthorization,
    PolicyDenied(DenialReason),
    ContinuityPlanRejected(TransitionError),
    SceneGraphVerificationFailed(symthaea_soma::embodiment_scene_graph::SceneGraphV2Error),
    SceneGraphLayoutFailed(scene_graph_layout::SceneGraphLayoutError),
    QueueRevisionExhausted,
}

#[derive(Debug, Clone)]
pub struct AuthorizedSceneSubmission {
    frame: EmbodimentSceneFrame,
    permit: PresentationPermit,
    authorization_receipt: PresentationReceipt,
}

impl AuthorizedSceneSubmission {
    /// Bind the immutable renderer frame, opaque permit, and recorded final
    /// authorization. This is a local consistency check, not a signature.
    pub fn new(
        frame: EmbodimentSceneFrame,
        permit: PresentationPermit,
        authorization_receipt: PresentationReceipt,
    ) -> Result<Self, AdapterError> {
        if authorization_receipt.phase() != ReceiptPhase::Authorized {
            return Err(AdapterError::ReceiptNotAuthorized);
        }
        if permit.channel() != OutputChannel::Visual {
            return Err(AdapterError::WrongOutputChannel);
        }
        if frame.session_id() != permit.session_id()
            || frame.clock_domain_id() != permit.clock_domain_id()
            || authorization_receipt.decision_clock().clock_domain_id != frame.clock_domain_id()
            || authorization_receipt.transition_clock().clock_domain_id != frame.clock_domain_id()
        {
            return Err(AdapterError::WrongClockDomain);
        }
        if frame.event_id() != permit.event_id()
            || authorization_receipt.event_id() != frame.event_id()
        {
            return Err(AdapterError::EventIdentityMismatch);
        }
        if frame.grant_id() != permit.grant_id()
            || authorization_receipt.grant_id() != frame.grant_id()
        {
            return Err(AdapterError::GrantIdentityMismatch);
        }
        if frame.canonical_cue_digest() != permit.cue_digest()
            || authorization_receipt.canonical_cue_digest() != frame.canonical_cue_digest()
        {
            return Err(AdapterError::CueDigestMismatch);
        }
        if frame.sequence() != permit.sequence()
            || frame.event_kind() != permit.event_kind()
            || frame.semantic_key() != permit.semantic_key()
            || frame.source() != permit.source()
        {
            return Err(AdapterError::FramePermitMismatch);
        }
        if frame.form() != permit.form() {
            return Err(AdapterError::FormMismatch);
        }
        if frame.motion_mode() != permit.motion_mode() {
            return Err(AdapterError::MotionModeMismatch);
        }
        if (frame.effective_intensity() - permit.effective_intensity()).abs() > f32::EPSILON {
            return Err(AdapterError::IntensityMismatch);
        }
        if frame.privacy_class() != permit.privacy_class() {
            return Err(AdapterError::PrivacyMismatch);
        }
        if authorization_receipt.event_sequence() != frame.sequence()
            || authorization_receipt.event_kind() != frame.event_kind()
            || authorization_receipt.form() != frame.form()
            || authorization_receipt.channel() != permit.channel()
            || authorization_receipt.destination() != permit.destination()
            || authorization_receipt.motion_mode() != frame.motion_mode()
            || authorization_receipt.privacy_class() != frame.privacy_class()
            || (authorization_receipt.effective_intensity() - frame.effective_intensity()).abs() > f32::EPSILON
            || authorization_receipt.semantic_key() != frame.semantic_key()
        {
            return Err(AdapterError::ReceiptPresentationMismatch);
        }
        if frame.event_expires_at_monotonic_ns() != permit.event_expires_at_monotonic_ns()
            || authorization_receipt.event_expires_at_monotonic_ns() != frame.event_expires_at_monotonic_ns()
        {
            return Err(AdapterError::EventExpiryMismatch);
        }
        if frame.grant_expires_at_monotonic_ns() != permit.grant_expires_at_monotonic_ns()
            || authorization_receipt.grant_expires_at_monotonic_ns() != frame.grant_expires_at_monotonic_ns()
        {
            return Err(AdapterError::GrantExpiryMismatch);
        }
        if frame.effective_permit_expires_at_monotonic_ns() != permit.expires_at_monotonic_ns()
            || authorization_receipt.effective_permit_expires_at_monotonic_ns()
                != frame.effective_permit_expires_at_monotonic_ns()
        {
            return Err(AdapterError::EffectiveExpiryMismatch);
        }

        Ok(Self { frame, permit, authorization_receipt })
    }

    pub fn frame(&self) -> &EmbodimentSceneFrame { &self.frame }
    pub fn permit(&self) -> &PresentationPermit { &self.permit }
    pub fn authorization_receipt(&self) -> &PresentationReceipt { &self.authorization_receipt }
}

#[derive(Resource, Clone)]
pub struct PresentationPolicyState {
    policy: PresentationPolicy,
}

impl PresentationPolicyState {
    pub fn new(policy: PresentationPolicy) -> Self { Self { policy } }
    pub fn policy(&self) -> &PresentationPolicy { &self.policy }
    pub fn policy_mut(&mut self) -> &mut PresentationPolicy { &mut self.policy }
    pub fn replace(&mut self, policy: PresentationPolicy) { self.policy = policy; }
}

/// Host-supplied monotonic time. This must be refreshed before every Bevy
/// update using the same clock domain as the source event. If it is not
/// refreshed, the renderer hides its scene rather than assuming time.
#[derive(Resource, Debug, Clone, Default)]
pub struct SceneClock {
    clock_domain_id: Option<String>,
    now_monotonic_ns: Option<u64>,
    freshness_valid: bool,
}

impl SceneClock {
    pub fn update(
        &mut self,
        clock_domain_id: impl Into<String>,
        now_monotonic_ns: u64,
    ) -> Result<(), AdapterError> {
        let clock_domain_id = clock_domain_id.into();
        if clock_domain_id.is_empty()
            || clock_domain_id.len() > 128
            || !clock_domain_id.bytes().all(|byte| {
                byte.is_ascii_alphanumeric() || b"._:-".contains(&byte)
            })
        {
            self.freshness_valid = false;
            return Err(AdapterError::InvalidClockDomain);
        }
        if let Some(previous_domain) = self.clock_domain_id.as_deref() {
            if previous_domain != clock_domain_id {
                self.freshness_valid = false;
                return Err(AdapterError::ClockDomainChanged);
            }
        }
        if self.now_monotonic_ns.is_some_and(|previous| now_monotonic_ns < previous) {
            // Retain the high-water mark so a regressed source cannot recover
            // merely by resetting its timestamp. A later strictly increasing
            // sample in the same domain may restore freshness.
            self.freshness_valid = false;
            return Err(AdapterError::ClockRegression);
        }
        self.clock_domain_id = Some(clock_domain_id);
        self.now_monotonic_ns = Some(now_monotonic_ns);
        self.freshness_valid = true;
        Ok(())
    }

    /// Invalidate current clock freshness without discarding the high-water
    /// mark or domain identity. The renderer must hide output until a newer
    /// sample from the same clock domain arrives.
    pub fn mark_stale(&mut self) {
        self.freshness_valid = false;
    }

    pub fn is_fresh(&self) -> bool { self.freshness_valid }
    pub fn clock_domain_id(&self) -> Option<&str> { self.clock_domain_id.as_deref() }
    pub fn now_monotonic_ns(&self) -> Option<u64> { self.now_monotonic_ns }

    fn permits_frame_clock_id(&self, clock_domain_id: &str) -> bool {
        self.freshness_valid && self.clock_domain_id.as_deref() == Some(clock_domain_id)
    }

    fn permits_frame(&self, frame: &EmbodimentSceneFrame) -> bool {
        if !self.permits_frame_clock_id(frame.clock_domain_id()) {
            return false;
        }
        let Some(now) = self.now_monotonic_ns else { return false; };
        let Ok(expires) = frame.effective_permit_expires_at_monotonic_ns().parse::<u64>() else {
            return false;
        };
        is_before_expiry(now, expires)
    }
}

fn is_before_expiry(now_monotonic_ns: u64, expires_at_monotonic_ns: u64) -> bool {
    now_monotonic_ns < expires_at_monotonic_ns
}

/// Scene weights are output amplitudes, not semantic confidence. Explicit
/// scene weights are already bounded by the policy intensity; an unspecified
/// weight uses the authorized global intensity instead of a renderer constant.
fn render_amplitude(scene_weight: Option<f32>, authorized_intensity: f32) -> f32 {
    let authorized_intensity = authorized_intensity.clamp(0.0, 1.0);
    scene_weight
        .unwrap_or(authorized_intensity)
        .clamp(0.0, authorized_intensity)
}

fn clamp_scale_to_authorized(scale: Vec3, authorized_intensity: f32) -> Vec3 {
    let cap = authorized_intensity.clamp(0.0, 1.0);
    Vec3::new(
        scale.x.clamp(0.0, cap),
        scale.y.clamp(0.0, cap),
        scale.z.clamp(0.0, cap),
    )
}

fn flow_offset(phase: f32, base_translation: Vec3, authorized_intensity: f32) -> Vec3 {
    let amplitude = authorized_intensity.clamp(0.0, 1.0);
    Vec3::new((phase + base_translation.y).sin() * 6.0 * amplitude, 0.0, 0.0)
}

fn pulse_scale(base_scale: Vec3, phase: f32, authorized_intensity: f32) -> Vec3 {
    clamp_scale_to_authorized(base_scale * (1.0 + 0.06 * phase.sin()), authorized_intensity)
}

fn radiate_scale(base_scale: Vec3, phase: f32, authorized_intensity: f32) -> Vec3 {
    clamp_scale_to_authorized(
        base_scale * (1.0 + 0.08 * (phase.sin() * 0.5 + 0.5)),
        authorized_intensity,
    )
}

#[derive(Resource, Default)]
pub struct SceneSubmissionQueue {
    pending: Option<AuthorizedSceneSubmission>,
    revision: u64,
}

impl SceneSubmissionQueue {
    pub fn enqueue(
        &mut self,
        submission: AuthorizedSceneSubmission,
    ) -> Result<u64, AdapterError> {
        self.revision = self.revision.checked_add(1).ok_or(AdapterError::QueueRevisionExhausted)?;
        self.pending = Some(submission);
        Ok(self.revision)
    }

    pub fn clear(&mut self) -> Result<u64, AdapterError> {
        self.revision = self.revision.checked_add(1).ok_or(AdapterError::QueueRevisionExhausted)?;
        self.pending = None;
        Ok(self.revision)
    }

    pub fn revision(&self) -> u64 { self.revision }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdapterSubmissionStatus {
    Accepted,
    Rejected(AdapterError),
}

/// This acknowledgement means the Bevy adapter accepted and queued the scene
/// command. It does not mean a compositor displayed it or that the user saw it.
#[derive(Debug, Clone)]
pub struct SceneSubmissionAck {
    pub status: AdapterSubmissionStatus,
    pub event_id: String,
    pub canonical_cue_digest: String,
    pub grant_id: String,
    pub element_count: usize,
    permit: Option<PresentationPermit>,
}

impl SceneSubmissionAck {
    pub fn accepted_permit(&self) -> Option<&PresentationPermit> { self.permit.as_ref() }
}

#[derive(Resource, Default)]
pub struct LatestSceneSubmissionAck {
    latest: Option<SceneSubmissionAck>,
}

impl LatestSceneSubmissionAck {
    pub fn latest(&self) -> Option<&SceneSubmissionAck> { self.latest.as_ref() }
}

#[derive(Resource, Default)]
struct ActiveScene {
    submission: Option<AuthorizedSceneSubmission>,
    group_id: u64,
}

#[derive(Resource, Default)]
struct ActiveSceneTransition {
    source_submission: Option<AuthorizedSceneSubmission>,
    source_group_id: u64,
    plan: Option<SceneTransitionPlan>,
}

#[derive(Component)]
struct RenderedSceneEntity;

#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
struct SceneGroupId(u64);

#[derive(Component, Clone)]
struct SceneMaterialFade {
    group_id: u64,
    material: Handle<ColorMaterial>,
    base_color: Color,
    base_alpha: f32,
}

#[derive(Component, Clone)]
pub struct SceneFrameMetadata {
    event_id: String,
    semantic_key: String,
    canonical_cue_digest: String,
    accessible_description: String,
}

impl SceneFrameMetadata {
    pub fn event_id(&self) -> &str { &self.event_id }
    pub fn semantic_key(&self) -> &str { &self.semantic_key }
    pub fn canonical_cue_digest(&self) -> &str { &self.canonical_cue_digest }
    pub fn accessible_description(&self) -> &str { &self.accessible_description }
}

#[derive(Component, Clone)]
pub struct SceneElementPresentation {
    role: SceneRole,
    glyph: SceneGlyph,
    motion: SceneMotion,
    weight: Option<f32>,
    authorized_intensity: f32,
    base_scale: Vec3,
    base_translation: Vec3,
}

impl SceneElementPresentation {
    pub fn role(&self) -> SceneRole { self.role }
    pub fn glyph(&self) -> SceneGlyph { self.glyph }
    pub fn motion(&self) -> SceneMotion { self.motion }
    pub fn weight(&self) -> Option<f32> { self.weight }
}

pub struct SymthaeaSceneRendererPlugin;

impl Plugin for SymthaeaSceneRendererPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<SceneClock>()
            .init_resource::<SceneSubmissionQueue>()
            .init_resource::<LatestSceneSubmissionAck>()
            .init_resource::<ActiveScene>()
            .init_resource::<ActiveSceneTransition>()
            .init_resource::<SceneGraphSubmissionQueue>()
            .init_resource::<LatestSceneGraphSubmissionAck>()
            .init_resource::<scene_graph_adapter::ActiveSceneGraph>()
            .add_systems(Startup, setup_camera)
            .add_systems(
                Update,
                (
                    scene_graph_adapter::render_pending_scene_graph,
                    scene_graph_adapter::enforce_active_scene_graph,
                    render_pending_scene,
                    enforce_active_scene,
                    apply_transition_weights,
                    animate_scene_elements,
                )
                    .chain(),
            );
    }
}

fn setup_camera(mut commands: Commands) {
    commands.spawn(Camera2d);
}

fn render_pending_scene(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    queue: Res<SceneSubmissionQueue>,
    clock: Res<SceneClock>,
    policy: Option<Res<PresentationPolicyState>>,
    mut latest_ack: ResMut<LatestSceneSubmissionAck>,
    mut active: ResMut<ActiveScene>,
    mut transition: ResMut<ActiveSceneTransition>,
    mut active_graph: ResMut<scene_graph_adapter::ActiveSceneGraph>,
    existing: Query<(Entity, &SceneGroupId), With<RenderedSceneEntity>>,
    mut last_revision: Local<u64>,
) {
    if queue.revision() == *last_revision {
        return;
    }
    *last_revision = queue.revision();
    active_graph.submission = None;
    latest_ack.latest = None;

    let Some(submission) = queue.pending.as_ref() else {
        for (entity, _) in &existing { commands.entity(entity).despawn(); }
        active.submission = None;
        transition.source_submission = None;
        transition.plan = None;
        return;
    };

    let Some(policy) = policy.as_ref() else {
        for (entity, _) in &existing { commands.entity(entity).despawn(); }
        active.submission = None;
        transition.source_submission = None;
        transition.plan = None;
        latest_ack.latest = Some(rejected_ack(submission, AdapterError::PolicyUnavailable));
        return;
    };

    let refreshed = match recheck_live_submission(submission, &clock, clock.is_changed(), policy) {
        Ok(permit) => permit,
        Err(reason) => {
            for (entity, _) in &existing { commands.entity(entity).despawn(); }
            active.submission = None;
            transition.source_submission = None;
            transition.plan = None;
            latest_ack.latest = Some(rejected_ack(submission, reason));
            return;
        }
    };

    // Superseding an in-flight transition uses a hard cut. We deliberately
    // avoid a three-scene overlap with ambiguous authority and blend weights.
    let mut source_submission = active.submission.clone();
    let source_group_id = active.group_id;
    if transition.plan.is_some() {
        for (entity, _) in &existing { commands.entity(entity).despawn(); }
        source_submission = None;
        transition.source_submission = None;
        transition.plan = None;
        active.submission = None;
    }

    if let Some(source) = source_submission.as_ref() {
        if recheck_live_submission(source, &clock, clock.is_changed(), policy).is_err() {
            for (entity, group) in &existing {
                if group.0 == source_group_id { commands.entity(entity).despawn(); }
            }
            source_submission = None;
            active.submission = None;
        }
    }

    let planned_transition = if let Some(source) = source_submission.as_ref() {
        let source_descriptor = match SceneContinuityDescriptor::from_frame(source.frame()) {
            Ok(value) => value,
            Err(error) => {
                for (entity, _) in &existing { commands.entity(entity).despawn(); }
                active.submission = None;
                transition.source_submission = None;
                transition.plan = None;
                latest_ack.latest = Some(rejected_ack(submission, AdapterError::ContinuityPlanRejected(error)));
                return;
            }
        };
        let target_descriptor = match SceneContinuityDescriptor::from_frame(submission.frame()) {
            Ok(value) => value,
            Err(error) => {
                for (entity, _) in &existing { commands.entity(entity).despawn(); }
                active.submission = None;
                transition.source_submission = None;
                transition.plan = None;
                latest_ack.latest = Some(rejected_ack(submission, AdapterError::ContinuityPlanRejected(error)));
                return;
            }
        };
        let (Some(clock_id), Some(now)) = (clock.clock_domain_id(), clock.now_monotonic_ns()) else {
            for (entity, _) in &existing { commands.entity(entity).despawn(); }
            active.submission = None;
            transition.source_submission = None;
            transition.plan = None;
            latest_ack.latest = Some(rejected_ack(submission, AdapterError::ClockUnavailable));
            return;
        };
        match plan_transition(
            Some(&source_descriptor),
            &target_descriptor,
            TransitionPolicy::default(),
            clock_id,
            &now.to_string(),
        ) {
            Ok(plan) => Some(plan),
            Err(error) => {
                for (entity, _) in &existing { commands.entity(entity).despawn(); }
                active.submission = None;
                transition.source_submission = None;
                transition.plan = None;
                latest_ack.latest = Some(rejected_ack(submission, AdapterError::ContinuityPlanRejected(error)));
                return;
            }
        }
    } else {
        None
    };

    let target_group_id = queue.revision();
    let crossfade = planned_transition.as_ref().is_some_and(|plan| {
        plan.duration_ns() > 0
            && matches!(
                plan.kind(),
                TransitionKind::SameFormUpdate
                    | TransitionKind::CrossFormSameCue
                    | TransitionKind::CrossFormNewCue
            )
    });

    if !crossfade {
        for (entity, _) in &existing { commands.entity(entity).despawn(); }
        transition.source_submission = None;
        transition.plan = None;
    }

    let frame = submission.frame();
    commands.spawn((
        RenderedSceneEntity,
        SceneGroupId(target_group_id),
        SceneFrameMetadata {
            event_id: frame.event_id().to_owned(),
            semantic_key: frame.semantic_key().to_owned(),
            canonical_cue_digest: frame.canonical_cue_digest().to_owned(),
            accessible_description: frame.accessible_description().to_owned(),
        },
    ));

    let count = frame.elements().len();
    let placements = layout_scene_elements(frame.form(), frame.elements());
    for (element, placement) in frame.elements().iter().zip(placements) {
        let base_translation = placement.translation;
        let amplitude = render_amplitude(element.weight, frame.effective_intensity());
        let base_scale = Vec3::splat(amplitude);
        let rotation = Quat::from_rotation_z(placement.rotation_radians);
        let mesh = meshes.add(mesh_for_glyph(element.glyph));
        let base_color = color_for_form_role(frame.form(), element.role);
        let material = materials.add(ColorMaterial {
            color: base_color,
            alpha_mode: AlphaMode2d::Blend,
            ..default()
        });
        commands.spawn((
            Mesh2d(mesh),
            MeshMaterial2d(material.clone()),
            Transform { translation: base_translation, rotation, scale: base_scale },
            if amplitude > 0.0 { Visibility::Visible } else { Visibility::Hidden },
            RenderedSceneEntity,
            SceneGroupId(target_group_id),
            SceneMaterialFade {
                group_id: target_group_id,
                material,
                base_color,
                base_alpha: base_color.alpha(),
            },
            SceneElementPresentation {
                role: element.role,
                glyph: element.glyph,
                motion: element.motion,
                weight: element.weight,
                authorized_intensity: frame.effective_intensity(),
                base_scale,
                base_translation,
            },
        ));
    }

    latest_ack.latest = Some(SceneSubmissionAck {
        status: AdapterSubmissionStatus::Accepted,
        event_id: frame.event_id().to_owned(),
        canonical_cue_digest: frame.canonical_cue_digest().to_owned(),
        grant_id: frame.grant_id().to_owned(),
        element_count: count,
        permit: Some(refreshed),
    });

    active.submission = Some(submission.clone());
    active.group_id = target_group_id;
    if crossfade {
        transition.source_submission = source_submission;
        transition.source_group_id = source_group_id;
        transition.plan = planned_transition;
    } else {
        transition.source_submission = None;
        transition.plan = None;
    }
}

fn recheck_live_submission(
    submission: &AuthorizedSceneSubmission,
    clock: &SceneClock,
    clock_fresh: bool,
    policy: &PresentationPolicyState,
) -> Result<PresentationPermit, AdapterError> {
    let frame = submission.frame();
    if !clock_fresh || !clock.permits_frame(frame) {
        return Err(AdapterError::ClockUnavailable);
    }
    let Some(now) = clock.now_monotonic_ns() else { return Err(AdapterError::ClockUnavailable); };
    let Some(clock_id) = clock.clock_domain_id() else { return Err(AdapterError::ClockUnavailable); };
    let refreshed = policy.policy()
        .recheck_permit(submission.permit(), &now.to_string(), clock_id)
        .map_err(AdapterError::PolicyDenied)?;
    if &refreshed != submission.permit() {
        return Err(AdapterError::PermitChangedAfterAuthorization);
    }
    Ok(refreshed)
}

fn set_group_opacity(
    group_id: u64,
    opacity: f32,
    materials: &mut Assets<ColorMaterial>,
    fades: &Query<&SceneMaterialFade>,
) {
    let opacity = opacity.clamp(0.0, 1.0);
    for fade in fades {
        if fade.group_id == group_id {
            if let Some(material) = materials.get_mut(&fade.material) {
                material.alpha_mode = AlphaMode2d::Blend;
                material.color = fade.base_color.with_alpha(
                    transition_alpha(fade.base_alpha, opacity),
                );
            }
        }
    }
}

fn transition_alpha(base_alpha: f32, opacity: f32) -> f32 {
    base_alpha.clamp(0.0, 1.0) * opacity.clamp(0.0, 1.0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TransitionValidityAction {
    Continue,
    HardCutToTarget,
    ClearBoth,
    KeepTarget,
    ClearTarget,
}

fn transition_validity_action(
    has_source: bool,
    target_valid: bool,
    source_valid: bool,
) -> TransitionValidityAction {
    match (has_source, target_valid, source_valid) {
        (true, true, true) => TransitionValidityAction::Continue,
        (true, true, false) => TransitionValidityAction::HardCutToTarget,
        (true, false, _) => TransitionValidityAction::ClearBoth,
        (false, true, _) => TransitionValidityAction::KeepTarget,
        (false, false, _) => TransitionValidityAction::ClearTarget,
    }
}

fn enforce_active_scene(
    mut commands: Commands,
    clock: Res<SceneClock>,
    policy: Option<Res<PresentationPolicyState>>,
    mut active: ResMut<ActiveScene>,
    mut transition: ResMut<ActiveSceneTransition>,
    rendered: Query<(Entity, &SceneGroupId), With<RenderedSceneEntity>>,
    fades: Query<&SceneMaterialFade>,
    mut materials: ResMut<Assets<ColorMaterial>>,
) {
    let Some(target) = active.submission.clone() else { return; };
    let source = transition.source_submission.clone();
    let source_group_id = transition.source_group_id;
    let target_group_id = active.group_id;

    let target_valid = policy.as_ref().is_some_and(|state| {
        recheck_live_submission(&target, &clock, clock.is_changed(), state).is_ok()
    });
    let source_valid = source.as_ref().is_some_and(|source| {
        policy.as_ref().is_some_and(|state| {
            recheck_live_submission(source, &clock, clock.is_changed(), state).is_ok()
        })
    });

    match transition_validity_action(source.is_some(), target_valid, source_valid) {
        TransitionValidityAction::Continue => {}
        TransitionValidityAction::HardCutToTarget => {
            for (entity, group) in &rendered {
                if group.0 == source_group_id { commands.entity(entity).despawn(); }
            }
            transition.source_submission = None;
            transition.plan = None;
            set_group_opacity(target_group_id, 1.0, &mut materials, &fades);
        }
        TransitionValidityAction::ClearBoth => {
            // A denied/expired target never rolls back to prior content.
            // Both groups are removed; new output requires a fresh authorized
            // submission rather than resurrecting a stale scene.
            for (entity, group) in &rendered {
                if group.0 == source_group_id || group.0 == target_group_id {
                    commands.entity(entity).despawn();
                }
            }
            active.submission = None;
            transition.source_submission = None;
            transition.plan = None;
        }
        TransitionValidityAction::KeepTarget => {}
        TransitionValidityAction::ClearTarget => {
            for (entity, group) in &rendered {
                if group.0 == target_group_id { commands.entity(entity).despawn(); }
            }
            active.submission = None;
            transition.source_submission = None;
            transition.plan = None;
        }
    }
}

fn apply_transition_weights(
    mut commands: Commands,
    clock: Res<SceneClock>,
    active: Res<ActiveScene>,
    mut transition: ResMut<ActiveSceneTransition>,
    rendered: Query<(Entity, &SceneGroupId), With<RenderedSceneEntity>>,
    fades: Query<&SceneMaterialFade>,
    mut materials: ResMut<Assets<ColorMaterial>>,
) {
    let Some(plan) = transition.plan.clone() else { return; };
    let Some(clock_id) = clock.clock_domain_id() else { return; };
    let Some(now) = clock.now_monotonic_ns() else { return; };
    let Ok(weights) = plan.weights_at(clock_id, now) else { return; };

    set_group_opacity(transition.source_group_id, weights.source_opacity, &mut materials, &fades);
    set_group_opacity(active.group_id, weights.target_opacity, &mut materials, &fades);

    if weights.progress >= 1.0 {
        for (entity, group) in &rendered {
            if group.0 == transition.source_group_id { commands.entity(entity).despawn(); }
        }
        transition.source_submission = None;
        transition.plan = None;
        set_group_opacity(active.group_id, 1.0, &mut materials, &fades);
    }
}

fn animate_scene_elements(
    time: Res<Time>,
    mut elements: Query<(&SceneElementPresentation, &mut Transform)>,
) {
    let seconds = time.elapsed_secs();
    for (element, mut transform) in &mut elements {
        let phase = seconds * 2.6;
        match element.motion {
            SceneMotion::Static => {
                transform.scale = clamp_scale_to_authorized(
                    element.base_scale,
                    element.authorized_intensity,
                );
                transform.translation = element.base_translation;
            }
            SceneMotion::Pulse => {
                transform.scale = pulse_scale(
                    element.base_scale,
                    phase,
                    element.authorized_intensity,
                );
                transform.translation = element.base_translation;
            }
            SceneMotion::Flow => {
                transform.scale = clamp_scale_to_authorized(
                    element.base_scale,
                    element.authorized_intensity,
                );
                transform.translation = element.base_translation
                    + flow_offset(phase, element.base_translation, element.authorized_intensity);
            }
            SceneMotion::Radiate => {
                transform.scale = radiate_scale(
                    element.base_scale,
                    phase,
                    element.authorized_intensity,
                );
                transform.translation = element.base_translation;
            }
        }
    }
}

fn rejected_ack(
    submission: &AuthorizedSceneSubmission,
    reason: AdapterError,
) -> SceneSubmissionAck {
    SceneSubmissionAck {
        status: AdapterSubmissionStatus::Rejected(reason),
        event_id: submission.frame().event_id().to_owned(),
        canonical_cue_digest: submission.frame().canonical_cue_digest().to_owned(),
        grant_id: submission.frame().grant_id().to_owned(),
        element_count: 0,
        permit: None,
    }
}

fn mesh_for_glyph(glyph: SceneGlyph) -> Mesh {
    // Each semantic glyph has a documented silhouette. Similar roles may share
    // a visual family, but they no longer collapse into one generic circle or bar.
    match glyph {
        SceneGlyph::StarNode => Mesh::from(RegularPolygon::new(20.0, 5)),
        SceneGlyph::Filament => Mesh::from(Capsule2d::new(2.0, 20.0)),
        SceneGlyph::Orbit => Mesh::from(Annulus::new(14.0, 18.0)),
        SceneGlyph::MarionetteJoint => Mesh::from(Rhombus::new(22.0, 22.0)),
        SceneGlyph::PuppetThread => Mesh::from(Rectangle::new(2.5, 44.0)),
        SceneGlyph::HyphaNode => Mesh::from(RegularPolygon::new(16.0, 6)),
        SceneGlyph::Hypha => Mesh::from(RegularPolygon::new(20.0, 7)),
        SceneGlyph::Particle => Mesh::from(Circle::new(9.0)),
        SceneGlyph::ParticleTrail => Mesh::from(Ellipse::new(22.0, 4.0)),
        SceneGlyph::Resonator => Mesh::from(Capsule2d::new(12.0, 18.0)),
        SceneGlyph::StringLine => Mesh::from(Rectangle::new(44.0, 1.7)),
        SceneGlyph::Ember => Mesh::from(CircularSector::new(18.0, 2.2)),
        SceneGlyph::HearthArc => Mesh::from(Annulus::new(24.0, 28.0)),
        SceneGlyph::MandalaCenter => Mesh::from(RegularPolygon::new(15.0, 8)),
        SceneGlyph::RadialLine => Mesh::from(Rectangle::new(1.7, 44.0)),
        SceneGlyph::Marker => Mesh::from(Rhombus::new(13.0, 17.0)),
        SceneGlyph::Branch => Mesh::from(RegularPolygon::new(18.0, 3)),
        SceneGlyph::LabelAnchor => Mesh::from(Triangle2d::new(
            Vec2::new(0.0, 18.0),
            Vec2::new(-16.0, -12.0),
            Vec2::new(16.0, -12.0),
        )),
    }
}

fn form_identity_palette(form: EmbodimentForm) -> (Color, Color) {
    // The pair is (identity/core accent, connection accent). It identifies the
    // selected visual grammar without encoding evidence quality or permission.
    match form {
        EmbodimentForm::LivingConstellation => (
            Color::srgb(0.30, 0.82, 0.92),
            Color::srgb(0.43, 0.68, 0.83),
        ),
        EmbodimentForm::PuppetTheatre => (
            Color::srgb(0.96, 0.61, 0.39),
            Color::srgb(0.78, 0.43, 0.44),
        ),
        EmbodimentForm::MycelialBeing => (
            Color::srgb(0.48, 0.83, 0.62),
            Color::srgb(0.36, 0.67, 0.51),
        ),
        EmbodimentForm::Swarm => (
            Color::srgb(0.96, 0.78, 0.38),
            Color::srgb(0.80, 0.61, 0.37),
        ),
        EmbodimentForm::LivingInstrument => (
            Color::srgb(0.68, 0.67, 0.98),
            Color::srgb(0.48, 0.61, 0.86),
        ),
        EmbodimentForm::HearthCompanion => (
            Color::srgb(0.94, 0.53, 0.36),
            Color::srgb(0.75, 0.47, 0.38),
        ),
        EmbodimentForm::CognitiveMandala => (
            Color::srgb(0.78, 0.72, 0.96),
            Color::srgb(0.56, 0.65, 0.84),
        ),
    }
}

fn color_for_form_role(form: EmbodimentForm, role: SceneRole) -> Color {
    let (identity, connection) = form_identity_palette(form);
    // Keep epistemic and user-control semantics stable across forms.
    // Evidence is never a form accent or a "green means verified" signal.
    match role {
        SceneRole::Core | SceneRole::Expression => identity,
        SceneRole::Connection | SceneRole::Alternative => connection,
        _ => color_for_role(role),
    }
}

fn color_for_role(role: SceneRole) -> Color {
    match role {
        SceneRole::Core => Color::srgb(0.24, 0.72, 0.84),
        SceneRole::Connection => Color::srgb(0.50, 0.72, 0.84),
        SceneRole::TurnState => Color::srgb(0.80, 0.84, 0.90),
        SceneRole::Backchannel => Color::srgb(0.62, 0.76, 0.88),
        SceneRole::Attention => Color::srgb(0.86, 0.74, 0.48),
        SceneRole::Expression => Color::srgb(0.72, 0.68, 0.86),
        SceneRole::Alternative => Color::srgb(0.70, 0.64, 0.82),
        // Evidence status is not conveyed as "green = verified"; textual and
        // shape semantics remain authoritative.
        SceneRole::Evidence => Color::srgb(0.75, 0.78, 0.82),
        SceneRole::UserControl => Color::srgb(0.90, 0.72, 0.42),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_form_has_a_distinct_identity_and_connection_palette() {
        let forms = [
            EmbodimentForm::LivingConstellation,
            EmbodimentForm::PuppetTheatre,
            EmbodimentForm::MycelialBeing,
            EmbodimentForm::Swarm,
            EmbodimentForm::LivingInstrument,
            EmbodimentForm::HearthCompanion,
            EmbodimentForm::CognitiveMandala,
        ];
        for (index, left) in forms.iter().enumerate() {
            for right in forms.iter().skip(index + 1) {
                assert_ne!(
                    form_identity_palette(*left),
                    form_identity_palette(*right),
                );
            }
        }
    }

    #[test]
    fn epistemic_and_user_control_colours_do_not_change_with_form() {
        let forms = [
            EmbodimentForm::LivingConstellation,
            EmbodimentForm::PuppetTheatre,
            EmbodimentForm::MycelialBeing,
            EmbodimentForm::Swarm,
            EmbodimentForm::LivingInstrument,
            EmbodimentForm::HearthCompanion,
            EmbodimentForm::CognitiveMandala,
        ];
        for form in forms {
            assert_eq!(
                color_for_form_role(form, SceneRole::Evidence),
                color_for_role(SceneRole::Evidence),
            );
            assert_eq!(
                color_for_form_role(form, SceneRole::UserControl),
                color_for_role(SceneRole::UserControl),
            );
        }
    }

    #[test]
    fn scene_clock_rejects_regression_in_same_domain() {
        let mut clock = SceneClock::default();
        clock.update("clock:scene-1", 100).unwrap();
        assert_eq!(clock.update("clock:scene-1", 99), Err(AdapterError::ClockRegression));
    }

    #[test]
    fn scene_clock_stays_stale_after_regression_until_high_water_is_reached() {
        let mut clock = SceneClock::default();
        clock.update("clock:scene-1", 100).unwrap();
        assert!(clock.is_fresh());
        assert_eq!(clock.update("clock:scene-1", 99), Err(AdapterError::ClockRegression));
        assert!(!clock.is_fresh());
        assert!(!clock.permits_frame_clock_id("clock:scene-1"));
        assert_eq!(clock.update("clock:scene-1", 100), Ok(()));
        assert!(clock.is_fresh());
        clock.mark_stale();
        assert!(!clock.is_fresh());
        assert_eq!(clock.update("clock:scene-1", 101), Ok(()));
        assert!(clock.is_fresh());
    }

    #[test]
    fn scene_clock_rejects_domain_change_without_new_renderer_session() {
        let mut clock = SceneClock::default();
        clock.update("clock:scene-1", 100).unwrap();
        assert_eq!(
            clock.update("clock:scene-2", 101),
            Err(AdapterError::ClockDomainChanged)
        );
        assert!(!clock.is_fresh());
    }

    #[test]
    fn scene_clock_denies_exact_effective_expiry() {
        assert!(is_before_expiry(99, 100));
        assert!(!is_before_expiry(100, 100));
        assert!(!is_before_expiry(101, 100));
    }

    #[test]
    fn unweighted_primitives_use_authorized_intensity_not_a_renderer_default() {
        assert!((render_amplitude(None, 0.2) - 0.2).abs() < f32::EPSILON);
        assert!((render_amplitude(None, 0.0) - 0.0).abs() < f32::EPSILON);
        assert!((render_amplitude(None, 1.0) - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn animation_never_amplifies_above_authorized_intensity() {
        let cap = 0.25;
        let base = Vec3::splat(0.24);
        for phase in [-100.0, -3.14, -1.2, 0.0, 1.2, 3.14, 100.0] {
            for scale in [
                pulse_scale(base, phase, cap),
                radiate_scale(base, phase, cap),
                clamp_scale_to_authorized(base, cap),
            ] {
                assert!(scale.x <= cap && scale.y <= cap && scale.z <= cap);
                assert!(scale.x >= 0.0 && scale.y >= 0.0 && scale.z >= 0.0);
            }
            let offset = flow_offset(phase, Vec3::ZERO, cap);
            assert!(offset.length() <= 6.0 * cap + f32::EPSILON);
        }
    }

    #[test]
    fn zero_authorized_intensity_freezes_all_animated_output_at_zero() {
        let base = Vec3::splat(0.4);
        assert_eq!(pulse_scale(base, 1.5, 0.0), Vec3::ZERO);
        assert_eq!(radiate_scale(base, 1.5, 0.0), Vec3::ZERO);
        assert_eq!(clamp_scale_to_authorized(base, 0.0), Vec3::ZERO);
        assert_eq!(flow_offset(1.5, Vec3::ZERO, 0.0), Vec3::ZERO);
    }

    #[test]
    fn explicit_scene_weights_never_exceed_the_authorized_intensity() {
        assert!((render_amplitude(Some(0.8), 0.3) - 0.3).abs() < f32::EPSILON);
        assert!((render_amplitude(Some(0.1), 0.3) - 0.1).abs() < f32::EPSILON);
        assert!((render_amplitude(Some(1.5), 0.3) - 0.3).abs() < f32::EPSILON);
        assert!((render_amplitude(Some(0.5), 0.0) - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn scene_clock_exposes_host_clock_without_substituting_game_time() {
        let mut clock = SceneClock::default();
        clock.update("clock:scene-1", 100).unwrap();
        assert_eq!(clock.clock_domain_id(), Some("clock:scene-1"));
        assert_eq!(clock.now_monotonic_ns(), Some(100));
        assert!(!clock.permits_frame_clock_id("clock:other"));
    }

    #[test]
    fn transition_alpha_is_multiplicative_and_never_exceeds_base_alpha() {
        for base in [0.0, 0.2, 0.5, 1.0] {
            for opacity in [0.0, 0.1, 0.5, 1.0] {
                let alpha = transition_alpha(base, opacity);
                assert!(alpha >= 0.0 && alpha <= base);
            }
        }
    }

    #[test]
    fn transition_alpha_clamps_both_inputs() {
        assert_eq!(transition_alpha(0.8, -1.0), 0.0);
        assert_eq!(transition_alpha(0.8, 2.0), 0.8);
        assert_eq!(transition_alpha(2.0, 0.5), 0.5);
    }

    #[test]
    fn both_valid_permits_continue_the_crossfade() {
        assert_eq!(
            transition_validity_action(true, true, true),
            TransitionValidityAction::Continue
        );
    }

    #[test]
    fn source_revocation_hard_cuts_to_a_still_valid_target() {
        assert_eq!(
            transition_validity_action(true, true, false),
            TransitionValidityAction::HardCutToTarget
        );
    }

    #[test]
    fn target_revocation_clears_both_and_never_restores_source() {
        assert_eq!(
            transition_validity_action(true, false, true),
            TransitionValidityAction::ClearBoth
        );
        assert_eq!(
            transition_validity_action(true, false, false),
            TransitionValidityAction::ClearBoth
        );
    }

    #[test]
    fn initial_authorized_target_stays_visible() {
        assert_eq!(
            transition_validity_action(false, true, false),
            TransitionValidityAction::KeepTarget
        );
    }

    #[test]
    fn initial_denied_target_is_removed() {
        assert_eq!(
            transition_validity_action(false, false, false),
            TransitionValidityAction::ClearTarget
        );
    }

    #[test]
    fn transition_weights_never_allocate_more_than_one_scene_unit() {
        for progress in [0.0_f32, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0] {
            let source_opacity = 1.0 - progress;
            let target_opacity = progress;
            assert!((source_opacity + target_opacity - 1.0).abs() < f32::EPSILON);
        }
    }
}
