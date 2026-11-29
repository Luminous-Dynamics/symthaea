// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root

//! Optional Leptos host for the Symthaea Soma Bevy renderer.
//!
//! This crate deliberately owns no consent authority. The parent application
//! may supply an already-authenticated initial policy and may submit opaque,
//! prepared scene submissions. The viewport never creates grants from UI
//! messages and never treats renderer acknowledgements as display evidence.
//!
//! The canvas bridge is transport/lifecycle infrastructure, not an
//! authorization boundary or an independent presentation observer.

use bevy::prelude::*;
use leptos::prelude::*;
use leptos_bevy_canvas::prelude::BevyCanvas;
use symthaea_soma_bevy::SymthaeaSceneRendererPlugin;

use leptos_bevy_canvas::prelude::{
    message_b2l, message_l2b, BevyMessageReceiver, BevyMessageSender,
    LeptosBevyApp, LeptosChannelMessageSender, LeptosMessageReceiver, LeptosMessageSender,
};
use leptos_bevy_canvas::systems::ImportLeptosMessageSet;
use symthaea_soma::embodiment_policy::{
    ConsentGrant, OutputChannel, PresentationPolicy,
};
use symthaea_soma::embodiment_receipt::{NotSubmittedReason, PresentationReceipt, ReceiptError, ReceiptStamp};
use symthaea_soma_bevy::{
    LatestSceneSubmissionAck, PresentationPolicyState, SceneClock, SceneSubmissionQueue,
    SceneSubmissionAck,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub mod host;
pub use host::{
    prepare_visual_submission, record_channel_closed, record_renderer_acknowledgement,
    record_submission_backpressured,
    record_submission_not_sent, record_unknown_handoff,
    PreparedViewportScene, ViewportHostError,
};

/// Error sampling the browser's monotonic Performance clock.
#[derive(Debug)]
pub enum BrowserClockError {
    WindowUnavailable,
    PerformanceUnavailable,
    InvalidTimestamp,
    InvalidClockDomain(ReceiptError),
}

impl std::fmt::Display for BrowserClockError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for BrowserClockError {}

/// Sample the window's monotonic clock as a Soma ReceiptStamp.
///
/// Event producers, policy-grant installation and the embedded Bevy sampler
/// must use the same clock domain ID and this same window Performance clock.
/// Do not use Date::now(), Bevy Time, or a worker-local time origin as a
/// substitute. The Bevy side samples the same Performance timeline each
/// update; no per-frame Leptos message is needed.
pub fn sample_browser_performance_stamp(
    clock_domain_id: impl Into<String>,
) -> Result<ReceiptStamp, BrowserClockError> {
    let now_ns = browser_performance_now_ns()?;
    ReceiptStamp::new(clock_domain_id, now_ns.to_string())
        .map_err(BrowserClockError::InvalidClockDomain)
}

fn performance_milliseconds_to_ns(now_ms: f64) -> Result<u64, BrowserClockError> {
    if !now_ms.is_finite() || now_ms < 0.0 {
        return Err(BrowserClockError::InvalidTimestamp);
    }
    let now_ns = now_ms * 1_000_000.0;
    // u64::MAX rounds up when converted to f64; use a strict bound so the
    // float-to-integer conversion can never silently saturate.
    if !now_ns.is_finite() || now_ns >= u64::MAX as f64 {
        return Err(BrowserClockError::InvalidTimestamp);
    }
    Ok(now_ns.floor() as u64)
}

fn browser_performance_now_ns() -> Result<u64, BrowserClockError> {
    #[cfg(target_arch = "wasm32")]
    {
        let window = web_sys::window().ok_or(BrowserClockError::WindowUnavailable)?;
        let performance = window
            .performance()
            .ok_or(BrowserClockError::PerformanceUnavailable)?;
        performance_milliseconds_to_ns(performance.now())
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        Err(BrowserClockError::WindowUnavailable)
    }
}

#[derive(Resource, Debug, Clone)]
struct BrowserClockDomain {
    clock_domain_id: String,
    host_enabled: Arc<AtomicBool>,
}

fn refresh_browser_source_clock(
    domain: Option<Res<BrowserClockDomain>>,
    mut clock: ResMut<SceneClock>,
) {
    #[cfg(target_arch = "wasm32")]
    {
        let Some(domain) = domain else {
            clock.mark_stale();
            return;
        };
        if !domain.host_enabled.load(Ordering::Acquire) {
            clock.mark_stale();
            return;
        }
        match browser_performance_now_ns() {
            Ok(now_ns) => {
                if clock.update(domain.clock_domain_id.clone(), now_ns).is_err() {
                    clock.mark_stale();
                }
            }
            Err(_) => clock.mark_stale(),
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = domain;
        clock.mark_stale();
    }
}


/// Typed host-to-renderer commands. This channel transports already prepared
/// submissions and clock/policy updates; it never creates consent by itself.
#[derive(Message)]
enum ViewportHostMessage {
    Submit {
        prepared: PreparedViewportScene,
        in_flight: Arc<AtomicBool>,
    },
    Policy(ViewportPolicyCommand),
    PauseAndClear,
}

#[derive(Clone)]
enum ViewportPolicyCommand {
    SetPaused(bool),
    SetReducedMotion(bool),
    RevokeChannel(OutputChannel),
    CancelEvent(String),
    Grant(ConsentGrant),
}

/// Acknowledgement copied from the renderer's existing exact submission
/// receipt. It is adapter acceptance only, never proof that pixels were shown.
#[derive(Clone)]
pub enum ViewportRendererOutcome {
    Adapter(SceneSubmissionAck),
    OutcomeUnknown,
    NotSubmitted(NotSubmittedReason),
}

#[derive(Message, Clone)]
pub struct ViewportRendererAck {
    pub prepared: PreparedViewportScene,
    pub outcome: ViewportRendererOutcome,
    in_flight: Arc<AtomicBool>,
}
impl ViewportRendererAck {
    /// Reconcile the exact attempt that travelled through the Bevy queue.
    /// An ECS acknowledgement records Submitted only; it never marks Observed.
    pub fn record(
        &self,
        ledger: &mut symthaea_soma::embodiment_receipt::PresentationReceiptLedger,
        clock: ReceiptStamp,
    ) -> Result<PresentationReceipt, ViewportHostError> {
        let unknown = matches!(&self.outcome, ViewportRendererOutcome::OutcomeUnknown);
        let receipt = match &self.outcome {
            ViewportRendererOutcome::Adapter(ack) => {
                record_renderer_acknowledgement(ledger, &self.prepared, ack, clock)
            }
            ViewportRendererOutcome::OutcomeUnknown => {
                record_unknown_handoff(ledger, &self.prepared, clock)
            }
            ViewportRendererOutcome::NotSubmitted(reason) => {
                record_submission_not_sent(ledger, &self.prepared, clock, *reason)
            }
        }?;
        // Unknown is deliberately not released by merely recording Unknown.
        // The parent must reconcile it against independent evidence first.
        if !unknown {
            self.in_flight.store(false, Ordering::Release);
        }
        Ok(receipt)
    }

    /// Release the single-in-flight gate only after the receipt ledger proves
    /// that an OutcomeUnknown attempt has been reconciled by an observer or a
    /// terminal failure. Submitted and unresolved phases remain blocked.
    pub fn release_after_independent_reconciliation(
        &self,
        ledger: &symthaea_soma::embodiment_receipt::PresentationReceiptLedger,
    ) -> Result<(), ViewportHostError> {
        let phase = ledger
            .status(self.attempt_id())
            .ok_or(ViewportHostError::UnknownAttempt)?
            .phase;
        if !matches!(
            phase,
            symthaea_soma::embodiment_receipt::ReceiptPhase::Observed
                | symthaea_soma::embodiment_receipt::ReceiptPhase::Failed
                | symthaea_soma::embodiment_receipt::ReceiptPhase::Stopped
        ) {
            return Err(ViewportHostError::UnresolvedOutcome);
        }
        self.in_flight.store(false, Ordering::Release);
        Ok(())
    }

    pub fn attempt_id(&self) -> &str {
        self.prepared.attempt_id()
    }
}

/// Host-only control handle returned to the parent Leptos component through
/// an explicit signal prop. It is not installed as descendant context. The
/// sender cannot manufacture a PresentationPermit; scene submission requires
/// a PreparedViewportScene returned by the host policy pipeline.
#[derive(Clone)]
pub struct ViewportHostSender {
    sender: LeptosMessageSender<ViewportHostMessage>,
    in_flight: Arc<AtomicBool>,
    host_enabled: Arc<AtomicBool>,
}

impl ViewportHostSender {
    pub fn submit(&self, prepared: &PreparedViewportScene) -> Result<(), ViewportHostError> {
        if self.in_flight.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).is_err() {
            return Err(ViewportHostError::SubmissionInFlight);
        }
        match self.sender.send(ViewportHostMessage::Submit {
            prepared: prepared.clone(),
            in_flight: Arc::clone(&self.in_flight),
        }) {
            Ok(()) => Ok(()),
            Err(_) => {
                self.in_flight.store(false, Ordering::Release);
                Err(ViewportHostError::ChannelClosed)
            }
        }
    }

    /// Mutate the host's policy and mirror the same operation to the
    /// renderer's existing policy object. The policy instance is never
    /// replaced, preserving its seen-grant and cancellation histories.
    pub fn set_paused(
        &self,
        local_policy: &mut PresentationPolicy,
        paused: bool,
    ) -> Result<(), ViewportHostError> {
        let previous = local_policy.clone();
        local_policy.set_paused(paused);
        if paused {
            self.host_enabled.store(false, Ordering::Release);
        }
        if self.sender.send(ViewportHostMessage::Policy(
            ViewportPolicyCommand::SetPaused(paused),
        )).is_err() {
            // A failed resume must not leave the local authority permissive.
            if !paused {
                *local_policy = previous;
            }
            return Err(ViewportHostError::ChannelClosed);
        }
        if paused {
            // Clearing is ordered after policy pause on the same channel.
            // This prevents a fast pause/resume pair from reviving a queued scene.
            self.sender.send(ViewportHostMessage::PauseAndClear)
                .map_err(|_| ViewportHostError::ChannelClosed)?;
        }
        Ok(())
    }

    pub fn set_reduced_motion(
        &self,
        local_policy: &mut PresentationPolicy,
        reduced_motion: bool,
    ) -> Result<(), ViewportHostError> {
        let previous = local_policy.clone();
        local_policy.set_reduced_motion(reduced_motion);
        if self.sender.send(ViewportHostMessage::Policy(
            ViewportPolicyCommand::SetReducedMotion(reduced_motion),
        )).is_err() {
            if !reduced_motion {
                *local_policy = previous;
            }
            return Err(ViewportHostError::ChannelClosed);
        }
        Ok(())
    }

    pub fn revoke_channel(
        &self,
        local_policy: &mut PresentationPolicy,
        channel: OutputChannel,
    ) -> Result<bool, ViewportHostError> {
        let changed = local_policy.revoke_channel(channel);
        if channel == OutputChannel::Visual {
            self.host_enabled.store(false, Ordering::Release);
        }
        self.sender.send(ViewportHostMessage::Policy(
            ViewportPolicyCommand::RevokeChannel(channel),
        )).map_err(|_| ViewportHostError::ChannelClosed)?;
        Ok(changed)
    }

    pub fn cancel_event(
        &self,
        local_policy: &mut PresentationPolicy,
        event_id: &str,
    ) -> Result<(), ViewportHostError> {
        local_policy.cancel_event(event_id)?;
        self.host_enabled.store(false, Ordering::Release);
        self.sender.send(ViewportHostMessage::Policy(
            ViewportPolicyCommand::CancelEvent(event_id.to_owned()),
        )).map_err(|_| ViewportHostError::ChannelClosed)
    }

    /// Add a grant to the same local policy object and the Bevy-owned copy.
    /// The parent must authenticate the consent provenance before this call.
    /// Reusing an old grant ID remains rejected by each policy's grant history.
    pub fn grant_authenticated(
        &self,
        local_policy: &mut PresentationPolicy,
        grant: ConsentGrant,
        clock: ReceiptStamp,
    ) -> Result<(), ViewportHostError> {
        let validated_clock = ReceiptStamp::new(
            clock.clock_domain_id.clone(),
            clock.monotonic_ns.clone(),
        )?;
        let previous = local_policy.clone();
        local_policy.grant(
            grant.clone(),
            &validated_clock.monotonic_ns,
            &validated_clock.clock_domain_id,
        )?;
        let command = ViewportPolicyCommand::Grant(grant);
        if self.sender.send(ViewportHostMessage::Policy(command)).is_err() {
            *local_policy = previous;
            return Err(ViewportHostError::ChannelClosed);
        }
        Ok(())
    }

    /// Fail closed locally and remotely, then clear the renderer queue. A
    /// disconnected channel leaves local policy paused; actual display stop
    /// remains unobserved until the independent observer reports it.
    pub fn pause_and_clear(
        &self,
        local_policy: &mut PresentationPolicy,
    ) -> Result<(), ViewportHostError> {
        self.set_paused(local_policy, true)
    }
}

#[derive(Resource, Default)]
struct ViewportActiveSubmission {
    prepared: Option<PreparedViewportScene>,
    in_flight: Option<Arc<AtomicBool>>,
}

fn apply_viewport_host_messages(
    mut reader: MessageReader<ViewportHostMessage>,
    mut current_policy: Option<ResMut<PresentationPolicyState>>,
    mut clock: ResMut<SceneClock>,
    browser_clock_domain: Option<Res<BrowserClockDomain>>,
    mut queue: ResMut<SceneSubmissionQueue>,
    mut active: ResMut<ViewportActiveSubmission>,
    mut acknowledgement_writer: MessageWriter<ViewportRendererAck>,
) {
    for message in reader.read() {
        match message {
            ViewportHostMessage::Submit { prepared, in_flight } => {
                if active.prepared.is_some() {
                    // The sender's atomic guard should prevent this. Keep a
                    // second defensive gate here; never overwrite a live
                    // latest-scene queue entry and silently lose its receipt.
                    // Do not clear the flag: it may be shared with the active
                    // submission and must remain locked until reconciliation.
                    let shares_active_flag = active.in_flight.as_ref()
                        .is_some_and(|active_flag| Arc::ptr_eq(active_flag, in_flight));
                    if !shares_active_flag {
                        in_flight.store(false, Ordering::Release);
                    }
                    acknowledgement_writer.write(ViewportRendererAck {
                        prepared: prepared.clone(),
                        outcome: ViewportRendererOutcome::NotSubmitted(NotSubmittedReason::HostBackpressure),
                        in_flight: Arc::clone(in_flight),
                    });
                } else if queue.enqueue(prepared.clone_submission()).is_err() {
                    acknowledgement_writer.write(ViewportRendererAck {
                        prepared: prepared.clone(),
                        outcome: ViewportRendererOutcome::NotSubmitted(NotSubmittedReason::RendererUnavailable),
                        in_flight: Arc::clone(in_flight),
                    });
                } else {
                    active.prepared = Some(prepared.clone());
                    active.in_flight = Some(Arc::clone(in_flight));
                }
            }
            ViewportHostMessage::Policy(command) => {
                let Some(snapshot) = current_policy.as_mut() else {
                    continue;
                };
                match command {
                    ViewportPolicyCommand::SetPaused(paused) => {
                        snapshot.policy_mut().set_paused(*paused);
                        if !*paused {
                            if let Some(domain) = browser_clock_domain.as_ref() {
                                domain.host_enabled.store(true, Ordering::Release);
                            }
                        }
                    }
                    ViewportPolicyCommand::SetReducedMotion(reduced_motion) => {
                        snapshot.policy_mut().set_reduced_motion(*reduced_motion);
                    }
                    ViewportPolicyCommand::RevokeChannel(channel) => {
                        snapshot.policy_mut().revoke_channel(*channel);
                    }
                    ViewportPolicyCommand::CancelEvent(event_id) => {
                        let _ = snapshot.policy_mut().cancel_event(event_id);
                    }
                    ViewportPolicyCommand::Grant(grant) => {
                        if clock.is_fresh() {
                            if let (Some(now), Some(clock_id)) =
                                (clock.now_monotonic_ns(), clock.clock_domain_id())
                            {
                                let now_text = now.to_string();
                                if snapshot.policy_mut().grant(
                                    grant.clone(),
                                    &now_text,
                                    clock_id,
                                ).is_ok() {
                                    if let Some(domain) = browser_clock_domain.as_ref() {
                                        domain.host_enabled.store(true, Ordering::Release);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            ViewportHostMessage::PauseAndClear => {
                if let Some(snapshot) = current_policy.as_mut() {
                    snapshot.policy_mut().set_paused(true);
                }
                if let Some(domain) = browser_clock_domain.as_ref() {
                    domain.host_enabled.store(false, Ordering::Release);
                }
                clock.mark_stale();
                let _ = queue.clear();
            }
        }
    }

}

fn forward_latest_renderer_ack(
    latest: Res<LatestSceneSubmissionAck>,
    mut active: ResMut<ViewportActiveSubmission>,
    mut writer: MessageWriter<ViewportRendererAck>,
) {
    // One scene is in flight at a time. Bind the adapter response to the exact
    // PreparedViewportScene/attempt; no event-id-only correlation is used.
    if !latest.is_changed() {
        return;
    }
    let Some(prepared) = active.prepared.take() else {
        return;
    };
    let outcome = match latest.latest() {
        Some(ack) => ViewportRendererOutcome::Adapter(ack.clone()),
        None => ViewportRendererOutcome::OutcomeUnknown,
    };
    if let Some(flag) = active.in_flight.take() {
        writer.write(ViewportRendererAck {
            prepared,
            outcome,
            in_flight: flag,
        });
    }
}

fn enqueue_host_receiver(
    app: &mut App,
    receiver: BevyMessageReceiver<ViewportHostMessage>,
    ack_sender: BevyMessageSender<ViewportRendererAck>,
) {
    app.init_resource::<ViewportActiveSubmission>()
        .import_message_from_leptos(receiver)
        .export_message_to_leptos(ack_sender)
        .add_systems(PreUpdate, refresh_browser_source_clock)
        .add_systems(
            PreUpdate,
            apply_viewport_host_messages
                .after(ImportLeptosMessageSet)
                .after(refresh_browser_source_clock),
        )
        .add_systems(Last, forward_latest_renderer_ack);
}


#[cfg(all(target_arch = "wasm32", feature = "webgl2", feature = "webgpu"))]
compile_error!("Select one Symthaea polyembodiment WASM backend: webgl2 or webgpu.");

const CANVAS_ID: &str = "symthaea-polyembodiment-canvas";

/// Accessible DOM shell around the interactive Bevy viewport.
///
/// The DOM status is authoritative about whether the host has reported an
/// active scene. Parent code may supply an initial policy; nested components
/// can submit only PreparedViewportScene capabilities produced by the host
/// policy pipeline. The bridge cannot authenticate consent provenance or
/// defend against compromised same-origin application code.
#[component]
pub fn EmbodimentViewport(
    #[prop(optional)] initial_policy: Option<PresentationPolicy>,
    #[prop(optional)] clock_domain_id: Option<String>,
    #[prop(optional)] host_sender_ready: Option<WriteSignal<Option<ViewportHostSender>>>,
    #[prop(optional)] ack_receiver_ready: Option<WriteSignal<Option<LeptosMessageReceiver<ViewportRendererAck>>>>,
) -> impl IntoView {
    let (host_sender, host_receiver) = message_l2b::<ViewportHostMessage>();
    let (ack_receiver, ack_sender) = message_b2l::<ViewportRendererAck>();
    let in_flight = Arc::new(AtomicBool::new(false));
    let host_enabled = Arc::new(AtomicBool::new(false));
    let host_sender = ViewportHostSender {
        sender: host_sender,
        in_flight,
        host_enabled: Arc::clone(&host_enabled),
    };
    let host_can_submit = initial_policy.is_some()
        && clock_domain_id.as_deref().is_some_and(|id| !id.is_empty());
    if let Some(ready) = host_sender_ready {
        // Do not expose a control surface that cannot ever authorize output:
        // the parent must supply both an initial default-deny policy and the
        // exact event-source monotonic clock domain.
        ready.set(if host_can_submit { Some(host_sender) } else { None });
        on_cleanup(move || ready.set(None));
    }
    if let Some(ready) = ack_receiver_ready {
        ready.set(Some(ack_receiver));
        on_cleanup(move || ready.set(None));
    }

    let init = move || {
        init_bevy_app(
            host_receiver,
            ack_sender,
            initial_policy,
            clock_domain_id,
            Arc::clone(&host_enabled),
        )
    };
    on_cleanup(move || host_enabled.store(false, Ordering::Release));

    view! {
        <section
            class="symthaea-polyembodiment-viewport"
            role="region"
            aria-label="Symthaea polyembodiment viewport"
            aria-describedby="symthaea-polyembodiment-status"
        >
            <h2>"Embodiment viewport"</h2>
            <p
                id="symthaea-polyembodiment-status"
                role="status"
                aria-live="polite"
            >
                "No scene is active yet. A scene is displayed only after the parent host supplies an authorized policy, a prepared scene submission, and a matching browser monotonic-clock domain."
            </p>
            <div
                class="symthaea-polyembodiment-canvas-frame"
                style="width:100%;height:clamp(22rem, 65vh, 48rem);min-height:22rem;position:relative;overflow:hidden;"
            >
                <BevyCanvas
                    init=init
                    canvas_id=CANVAS_ID.to_string()
                />
            </div>
            <p>
                "The canvas is a visual surface, not an authority source. An ECS acknowledgement is not evidence that a frame reached the display; Observed and Stopped remain reserved for the independent presentation observer."
            </p>
        </section>
    }
}

#[cfg(test)]
mod browser_clock_tests {
    use super::*;

    #[test]
    fn performance_clock_milliseconds_convert_to_integer_nanoseconds() {
        assert_eq!(performance_milliseconds_to_ns(0.0).unwrap(), 0);
        assert_eq!(performance_milliseconds_to_ns(12.345).unwrap(), 12_345_000);
        assert_eq!(performance_milliseconds_to_ns(1_000.000_001).unwrap(), 1_000_000_001);
    }

    #[test]
    fn invalid_performance_clock_values_fail_closed() {
        for sample in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.001, f64::MAX] {
            assert!(matches!(
                performance_milliseconds_to_ns(sample),
                Err(BrowserClockError::InvalidTimestamp)
            ));
        }
    }
}

fn init_bevy_app(
    host_receiver: BevyMessageReceiver<ViewportHostMessage>,
    ack_sender: BevyMessageSender<ViewportRendererAck>,
    initial_policy: Option<PresentationPolicy>,
    clock_domain_id: Option<String>,
    host_enabled: Arc<AtomicBool>,
) -> App {
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                canvas: Some(format!("#{CANVAS_ID}")),
                fit_canvas_to_parent: true,
                ..default()
            }),
            ..default()
        }),
    )
    .add_plugins(SymthaeaSceneRendererPlugin);
    enqueue_host_receiver(&mut app, host_receiver, ack_sender);
    if let Some(clock_domain_id) = clock_domain_id {
        app.insert_resource(BrowserClockDomain {
            clock_domain_id,
            host_enabled: Arc::clone(&host_enabled),
        });
    }
    if let Some(policy) = initial_policy {
        // The parent application must authenticate grant provenance before
        // passing this initial policy. The browser component is not an
        // authentication boundary against compromised same-origin code.
        app.insert_resource(PresentationPolicyState::new(policy));
    }

    // The optional initial policy is supplied only by the parent application
    // after its consent-provenance checks. No source-clock sample or scene is
    // installed here; the viewport remains hidden until those arrive.
    app
}
