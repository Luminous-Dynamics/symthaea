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

pub mod host;
pub use host::{
    prepare_visual_submission, record_renderer_acknowledgement, record_unknown_handoff,
    PreparedViewportScene, ViewportHostError,
};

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
pub fn EmbodimentViewport() -> impl IntoView {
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
                "No scene is active. The renderer starts without a presentation policy, source clock, or scene submission; it therefore has no authorized content to display."
            </p>
            <div
                class="symthaea-polyembodiment-canvas-frame"
                style="width:100%;height:clamp(22rem, 65vh, 48rem);min-height:22rem;position:relative;overflow:hidden;"
            >
                <BevyCanvas
                    init=init_bevy_app
                    canvas_id=CANVAS_ID.to_string()
                />
            </div>
            <p>
                "The canvas is a visual surface, not an authority source. An ECS acknowledgement is not evidence that a frame reached the display; Observed and Stopped remain reserved for the independent presentation observer."
            </p>
        </section>
    }
}

fn init_bevy_app() -> App {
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

    // Deliberately do not insert PresentationPolicyState, SceneClock samples,
    // or scene submissions here. The renderer's missing-policy path fails
    // closed. Only the trusted host may construct authorized submissions.
    app
}
