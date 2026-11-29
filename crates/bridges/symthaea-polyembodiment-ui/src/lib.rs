// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root

//! Optional Leptos host for the Symthaea Soma Bevy renderer.
//!
//! This crate deliberately owns no presentation authority. It mounts the
//! existing renderer with no policy, source clock, or scene submission. The
//! renderer therefore has no authorized content to display until a future
//! host integration explicitly supplies those resources.
//!
//! The canvas bridge is transport/lifecycle infrastructure, not an
//! authorization boundary or an independent presentation observer.

use bevy::prelude::*;
use leptos::prelude::*;
use leptos_bevy_canvas::prelude::BevyCanvas;
use symthaea_soma_bevy::SymthaeaSceneRendererPlugin;

use leptos_bevy_canvas::prelude::{
    message_b2l, message_l2b, BevyMessageReceiver, BevyMessageSender,
    LeptosBevyApp, LeptosChannelMessageSender, LeptosMessageSender,
};
use leptos_bevy_canvas::systems::ImportLeptosMessageSet;
use symthaea_soma::embodiment_policy::PresentationPolicy;
use symthaea_soma::embodiment_receipt::ReceiptStamp;
use symthaea_soma_bevy::{
    AuthorizedSceneSubmission, LatestSceneSubmissionAck,
    PresentationPolicyState, SceneClock, SceneSubmissionQueue, SceneSubmissionAck,
};

pub mod host;
pub use host::{
    prepare_visual_submission, record_renderer_acknowledgement, record_unknown_handoff,
    PreparedViewportScene, ViewportHostError,
};

/// Typed host-to-renderer commands. This channel transports already prepared
/// submissions and clock/policy updates; it never creates consent by itself.
#[derive(Message)]
enum ViewportHostMessage {
    Submit(AuthorizedSceneSubmission),
    InstallPolicy(PresentationPolicy),
    Clock(ReceiptStamp),
    PauseAndClear,
}

/// Acknowledgement copied from the renderer's existing exact submission
/// receipt. It is adapter acceptance only, never proof that pixels were shown.
#[derive(Message, Clone)]
pub struct ViewportRendererAck(pub SceneSubmissionAck);

/// Context handle for trusted host code and child components nested inside
/// EmbodimentViewport. The sender cannot manufacture a PresentationPermit;
/// scene submission requires a PreparedViewportScene returned by host policy.
#[derive(Clone)]
pub struct ViewportHostSender(LeptosMessageSender<ViewportHostMessage>);

impl ViewportHostSender {
    pub fn submit(&self, prepared: &PreparedViewportScene) -> Result<(), ViewportHostError> {
        self.0.send(ViewportHostMessage::Submit(prepared.clone_submission()))
            .map_err(|_| ViewportHostError::ChannelClosed)
    }

    /// Install only a policy whose grant provenance has already been
    /// authenticated by the host. PresentationPolicy itself is not an
    /// authentication system.
    pub fn install_authenticated_policy(
        &self,
        policy: PresentationPolicy,
    ) -> Result<(), ViewportHostError> {
        self.0.send(ViewportHostMessage::InstallPolicy(policy))
            .map_err(|_| ViewportHostError::ChannelClosed)
    }

    /// Refresh the Bevy source clock. The host must update this during every
    /// app update with the exact monotonic domain used by the canonical event.
    pub fn update_clock(&self, stamp: ReceiptStamp) -> Result<(), ViewportHostError> {
        self.0.send(ViewportHostMessage::Clock(stamp))
            .map_err(|_| ViewportHostError::ChannelClosed)
    }

    /// Fail closed and clear all renderer output. Resuming requires an
    /// explicitly installed policy snapshot, not a UI toggle.
    pub fn pause_and_clear(&self) -> Result<(), ViewportHostError> {
        self.0.send(ViewportHostMessage::PauseAndClear)
            .map_err(|_| ViewportHostError::ChannelClosed)
    }
}

#[derive(Resource, Default)]
struct ViewportBridgeDiagnostics {
    last_error: Option<String>,
}

fn apply_viewport_host_messages(
    mut reader: MessageReader<ViewportHostMessage>,
    mut commands: Commands,
    current_policy: Option<Res<PresentationPolicyState>>,
    mut clock: ResMut<SceneClock>,
    mut queue: ResMut<SceneSubmissionQueue>,
    mut diagnostics: ResMut<ViewportBridgeDiagnostics>,
) {
    let mut policy = current_policy.map(|value| (*value).clone());
    let mut policy_changed = false;

    for message in reader.read() {
        match message {
            ViewportHostMessage::Submit(submission) => {
                if let Err(error) = queue.enqueue(submission.clone()) {
                    diagnostics.last_error = Some(format!("scene queue rejected submission: {error:?}"));
                } else {
                    diagnostics.last_error = None;
                }
            }
            ViewportHostMessage::InstallPolicy(snapshot) => {
                policy = Some(PresentationPolicyState::new(snapshot.clone()));
                policy_changed = true;
            }
            ViewportHostMessage::Clock(stamp) => {
                match stamp.monotonic_ns.parse::<u64>() {
                    Ok(now) => {
                        if let Err(error) = clock.update(stamp.clock_domain_id.clone(), now) {
                            diagnostics.last_error = Some(format!("source clock rejected: {error:?}"));
                        } else {
                            diagnostics.last_error = None;
                        }
                    }
                    Err(_) => {
                        diagnostics.last_error = Some("source clock timestamp is not an unsigned decimal nanosecond value".to_owned());
                    }
                }
            }
            ViewportHostMessage::PauseAndClear => {
                if let Some(snapshot) = policy.as_mut() {
                    snapshot.policy_mut().set_paused(true);
                    policy_changed = true;
                }
                if let Err(error) = queue.clear() {
                    diagnostics.last_error = Some(format!("scene queue could not be cleared: {error:?}"));
                } else {
                    diagnostics.last_error = None;
                }
            }
        }
    }

    if policy_changed {
        if let Some(snapshot) = policy {
            commands.insert_resource(snapshot);
        }
    }
}

fn forward_latest_renderer_ack(
    latest: Res<LatestSceneSubmissionAck>,
    mut writer: MessageWriter<ViewportRendererAck>,
) {
    // This runs in Last, after renderer Update systems. Leptos receives this
    // acknowledgement on the following PostUpdate export cycle.
    if latest.is_changed() {
        if let Some(ack) = latest.latest() {
            writer.write(ViewportRendererAck(ack.clone()));
        }
    }
}

fn enqueue_host_receiver(
    app: &mut App,
    receiver: BevyMessageReceiver<ViewportHostMessage>,
    ack_sender: BevyMessageSender<ViewportRendererAck>,
) {
    app.init_resource::<ViewportBridgeDiagnostics>()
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
/// The DOM status is intentionally authoritative about the absence of an
/// authorized scene. A future host integration must add a verified,
/// low-frequency scene-submission channel without allowing UI messages to
/// create or widen presentation grants.
#[component]
pub fn EmbodimentViewport(#[prop(optional)] children: Option<Children>) -> impl IntoView {
    let (host_sender, host_receiver) = message_l2b::<ViewportHostMessage>();
    let (ack_receiver, ack_sender) = message_b2l::<ViewportRendererAck>();
    provide_context(ViewportHostSender(host_sender));
    provide_context(ack_receiver);
    let child_views = children.map(|children| children());

    let init = move || init_bevy_app(host_receiver, ack_sender);

    view! {
        <section
            class="symthaea-polyembodiment-viewport"
            role="region"
            aria-label="Symthaea polyembodiment viewport"
            aria-describedby="symthaea-polyembodiment-status"
        >
            <h2>"Embodiment viewport"</h2>
            {child_views}
            <p
                id="symthaea-polyembodiment-status"
                role="status"
                aria-live="polite"
            >
                "No scene is active. The renderer starts without a presentation policy, source clock, or scene submission; it therefore has no authorized content to display."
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

    // Deliberately do not insert PresentationPolicyState, SceneClock samples,
    // or scene submissions here. The renderer's missing-policy path fails
    // closed. Only the trusted host may construct authorized submissions.
    app
}
