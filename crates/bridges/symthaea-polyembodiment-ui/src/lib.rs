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
use symthaea_soma::embodiment_receipt::{NotSubmittedReason, PresentationReceipt, ReceiptStamp};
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

/// Typed host-to-renderer commands. This channel transports already prepared
/// submissions and clock/policy updates; it never creates consent by itself.
#[derive(Message)]
enum ViewportHostMessage {
    Submit {
        prepared: PreparedViewportScene,
        in_flight: Arc<AtomicBool>,
    },
    Clock(ReceiptStamp),
    Policy(ViewportPolicyCommand),
    PauseAndClear,
}

#[derive(Clone)]
enum ViewportPolicyCommand {
    SetPaused(bool),
    SetReducedMotion(bool),
    RevokeChannel(OutputChannel),
    CancelEvent(String),
    Grant {
        grant: ConsentGrant,
        clock: ReceiptStamp,
    },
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

    /// Refresh the Bevy source clock. The host must update this during every
    /// app update with the exact monotonic domain used by the canonical event.
    pub fn update_clock(&self, stamp: ReceiptStamp) -> Result<(), ViewportHostError> {
        let validated = ReceiptStamp::new(
            stamp.clock_domain_id.clone(),
            stamp.monotonic_ns.clone(),
        )?;
        self.sender.send(ViewportHostMessage::Clock(validated))
            .map_err(|_| ViewportHostError::ChannelClosed)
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
        let command = ViewportPolicyCommand::Grant {
            grant,
            clock: validated_clock,
        };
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
            ViewportHostMessage::Clock(stamp) => {
                if let Ok(now) = stamp.monotonic_ns.parse::<u64>() {
                    let _ = clock.update(stamp.clock_domain_id.clone(), now);
                }
            }
            ViewportHostMessage::Policy(command) => {
                let Some(snapshot) = current_policy.as_mut() else {
                    continue;
                };
                match command {
                    ViewportPolicyCommand::SetPaused(paused) => {
                        snapshot.policy_mut().set_paused(*paused);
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
                    ViewportPolicyCommand::Grant { grant, clock: grant_clock } => {
                        if let Ok(now) = grant_clock.monotonic_ns.parse::<u64>() {
                            if clock.update(grant_clock.clock_domain_id.clone(), now).is_ok() {
                                let _ = snapshot.policy_mut().grant(
                                    grant.clone(),
                                    &grant_clock.monotonic_ns,
                                    &grant_clock.clock_domain_id,
                                );
                            }
                        }
                    }
                }
            }
            ViewportHostMessage::PauseAndClear => {
                if let Some(snapshot) = current_policy.as_mut() {
                    snapshot.policy_mut().set_paused(true);
                }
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
        .add_systems(
            PreUpdate,
            apply_viewport_host_messages.after(ImportLeptosMessageSet),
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
    #[prop(optional)] host_sender_ready: Option<WriteSignal<Option<ViewportHostSender>>>,
    #[prop(optional)] ack_receiver_ready: Option<WriteSignal<Option<LeptosMessageReceiver<ViewportRendererAck>>>>,
) -> impl IntoView {
    let (host_sender, host_receiver) = message_l2b::<ViewportHostMessage>();
    let (ack_receiver, ack_sender) = message_b2l::<ViewportRendererAck>();
    let in_flight = Arc::new(AtomicBool::new(false));
    let host_sender = ViewportHostSender {
        sender: host_sender,
        in_flight,
    };
    if let Some(ready) = host_sender_ready {
        ready.set(Some(host_sender));
        on_cleanup(move || ready.set(None));
    }
    if let Some(ready) = ack_receiver_ready {
        ready.set(Some(ack_receiver));
        on_cleanup(move || ready.set(None));
    }

    let init = move || init_bevy_app(host_receiver, ack_sender, initial_policy);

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
                "No scene is active yet. A scene is displayed only after the parent host supplies an authorized policy, a prepared scene submission, and fresh source-clock samples."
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

fn init_bevy_app(
    host_receiver: BevyMessageReceiver<ViewportHostMessage>,
    ack_sender: BevyMessageSender<ViewportRendererAck>,
    initial_policy: Option<PresentationPolicy>,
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
