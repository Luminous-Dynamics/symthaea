// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later

//! # symthaea-optics
//!
//! Geometric optics for Symthaea, completing the applied classical-physics layer
//! (the core crates have Maxwell/FDTD, but no ray optics). Angles in radians.
//!
//! Pure std, zero dependencies, no symthaea-core link. Checked vs textbook.
//!
//! ## Scope
//!
//! - Thin-lens/mirror imaging (image distance, magnification).
//! - Snell's law refraction + total internal reflection (critical angle).
//! - Diffraction-grating orders.
//! - First-order sampled-camera imaging quality: diffraction, pixel aperture,
//!   motion blur, sensor Nyquist and an idealized MTF budget. This is not
//!   measured camera SFR and does not claim ISO 12233 conformity.
//! - Rolling-shutter row midpoint timing, constant image-plane-velocity
//!   correction and first-order timing covariance. This is not a full
//!   rolling-shutter pose/bundle-adjustment model.

pub mod geometric;
pub mod imaging_quality;
pub mod rolling_shutter;

pub use geometric::{
    critical_angle, grating_angle, image_distance, magnification, refraction_angle,
};
pub use imaging_quality::{
    ImagingQualityError, SamplingBudget, SamplingRegime, airy_first_zero_radius_m,
    diffraction_cutoff_cycles_per_m, diffraction_mtf, evaluate_sampling_budget, motion_blur_mtf,
    pixel_aperture_mtf, pixel_nyquist_cycles_per_m,
};
pub use rolling_shutter::{
    add_timing_uncertainty_to_pixel_covariance, correct_point_to_reference_time,
    project_constant_velocity, row_time_standard_uncertainty_s, RollingShutterConfig,
    RollingShutterError, RollingShutterObservation, ScanDirection,
};
