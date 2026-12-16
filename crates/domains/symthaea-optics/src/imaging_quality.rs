// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later

//! First-order sampled-camera imaging-quality budget.
//!
//! Combines ideal incoherent diffraction, rectangular pixel aperture and
//! directional uniform-motion blur. This is a design estimate, not a
//! replacement for measured camera SFR under ISO 12233:2024.
//!
//! Assumptions: monochromatic light, paraxial f-number, ideal circular pupil,
//! linear shift-invariant imaging, one-dimensional sampling, and separable
//! MTF factors. Aberrations, defocus, vignetting, CFA/demosaic, sharpening,
//! compression, sensor noise, nonlinear ISP and field dependence are excluded.

use std::f64::consts::PI;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImagingQualityError {
    InvalidPositiveFiniteInput,
    InvalidNonnegativeFiniteInput,
    PixelApertureExceedsPitch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplingRegime {
    SensorSamplingLimitedRelativeToDiffraction,
    DiffractionLimitedRelativeToSensorSampling,
    ApproximatelyBalanced,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingBudget {
    pub wavelength_m: f64,
    pub f_number: f64,
    pub pixel_pitch_m: f64,
    pub pixel_aperture_m: f64,
    pub projected_motion_blur_m: f64,
    pub diffraction_cutoff_cycles_per_m: f64,
    pub airy_first_zero_radius_m: f64,
    pub pixel_nyquist_cycles_per_m: f64,
    pub nyquist_to_diffraction_cutoff_ratio: f64,
    pub diffraction_mtf_at_nyquist: f64,
    pub pixel_aperture_mtf_at_nyquist: f64,
    pub motion_blur_mtf_at_nyquist: f64,
    pub combined_mtf_at_nyquist: f64,
    pub mtf50_cycles_per_m: Option<f64>,
    pub sampling_regime: SamplingRegime,
}

fn is_positive_finite(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

fn is_nonnegative_finite(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

fn sinc_pi_argument(x: f64) -> f64 {
    if x.abs() < 1.0e-12 {
        1.0
    } else {
        x.sin() / x
    }
}

/// Incoherent diffraction cutoff for an ideal circular pupil: 1/(lambda*N).
pub fn diffraction_cutoff_cycles_per_m(
    wavelength_m: f64,
    f_number: f64,
) -> Result<f64, ImagingQualityError> {
    if !is_positive_finite(wavelength_m) || !is_positive_finite(f_number) {
        return Err(ImagingQualityError::InvalidPositiveFiniteInput);
    }
    let denominator = wavelength_m * f_number;
    if !is_positive_finite(denominator) {
        return Err(ImagingQualityError::InvalidPositiveFiniteInput);
    }
    let cutoff = 1.0 / denominator;
    if !is_positive_finite(cutoff) {
        return Err(ImagingQualityError::InvalidPositiveFiniteInput);
    }
    Ok(cutoff)
}

/// Airy-disc first-zero radius in the image plane: 1.22*lambda*N.
pub fn airy_first_zero_radius_m(
    wavelength_m: f64,
    f_number: f64,
) -> Result<f64, ImagingQualityError> {
    if !is_positive_finite(wavelength_m) || !is_positive_finite(f_number) {
        return Err(ImagingQualityError::InvalidPositiveFiniteInput);
    }
    let radius = 1.22 * wavelength_m * f_number;
    if !is_positive_finite(radius) {
        return Err(ImagingQualityError::InvalidPositiveFiniteInput);
    }
    Ok(radius)
}

/// One-dimensional sensor Nyquist frequency: 1/(2*pixel_pitch).
pub fn pixel_nyquist_cycles_per_m(
    pixel_pitch_m: f64,
) -> Result<f64, ImagingQualityError> {
    if !is_positive_finite(pixel_pitch_m) {
        return Err(ImagingQualityError::InvalidPositiveFiniteInput);
    }
    let denominator = 2.0 * pixel_pitch_m;
    if !is_positive_finite(denominator) {
        return Err(ImagingQualityError::InvalidPositiveFiniteInput);
    }
    let nyquist = 1.0 / denominator;
    if !is_positive_finite(nyquist) {
        return Err(ImagingQualityError::InvalidPositiveFiniteInput);
    }
    Ok(nyquist)
}

/// Diffraction MTF for an ideal incoherent circular pupil.
pub fn diffraction_mtf(
    frequency_cycles_per_m: f64,
    wavelength_m: f64,
    f_number: f64,
) -> Result<f64, ImagingQualityError> {
    if !is_nonnegative_finite(frequency_cycles_per_m) {
        return Err(ImagingQualityError::InvalidNonnegativeFiniteInput);
    }
    let cutoff = diffraction_cutoff_cycles_per_m(wavelength_m, f_number)?;
    let rho = frequency_cycles_per_m / cutoff;
    if rho >= 1.0 {
        return Ok(0.0);
    }
    let root = (1.0 - rho * rho).max(0.0).sqrt();
    Ok((2.0 / PI) * (rho.acos() - rho * root))
}

/// MTF of a one-dimensional rectangular pixel aperture.
pub fn pixel_aperture_mtf(
    frequency_cycles_per_m: f64,
    pixel_aperture_m: f64,
) -> Result<f64, ImagingQualityError> {
    if !is_nonnegative_finite(frequency_cycles_per_m) {
        return Err(ImagingQualityError::InvalidNonnegativeFiniteInput);
    }
    if !is_positive_finite(pixel_aperture_m) {
        return Err(ImagingQualityError::InvalidPositiveFiniteInput);
    }
    let argument = PI * frequency_cycles_per_m * pixel_aperture_m;
    if !argument.is_finite() {
        return Err(ImagingQualityError::InvalidNonnegativeFiniteInput);
    }
    Ok(sinc_pi_argument(argument).abs())
}

/// Directional MTF of uniform linear motion over projected blur distance.
pub fn motion_blur_mtf(
    frequency_cycles_per_m: f64,
    projected_motion_blur_m: f64,
) -> Result<f64, ImagingQualityError> {
    if !is_nonnegative_finite(frequency_cycles_per_m)
        || !is_nonnegative_finite(projected_motion_blur_m)
    {
        return Err(ImagingQualityError::InvalidNonnegativeFiniteInput);
    }
    if projected_motion_blur_m == 0.0 {
        return Ok(1.0);
    }
    let argument = PI * frequency_cycles_per_m * projected_motion_blur_m;
    if !argument.is_finite() {
        return Err(ImagingQualityError::InvalidNonnegativeFiniteInput);
    }
    Ok(sinc_pi_argument(argument).abs())
}

fn combined_mtf(
    frequency: f64,
    wavelength_m: f64,
    f_number: f64,
    pixel_aperture_m: f64,
    projected_motion_blur_m: f64,
) -> Result<f64, ImagingQualityError> {
    Ok(diffraction_mtf(frequency, wavelength_m, f_number)?
        * pixel_aperture_mtf(frequency, pixel_aperture_m)?
        * motion_blur_mtf(frequency, projected_motion_blur_m)?)
}

fn first_mtf50_crossing(
    wavelength_m: f64,
    f_number: f64,
    pixel_aperture_m: f64,
    projected_motion_blur_m: f64,
    cutoff: f64,
) -> Result<Option<f64>, ImagingQualityError> {
    let samples = 4096;
    let mut previous_frequency = 0.0;
    let mut previous_value = 1.0;
    for index in 1..=samples {
        let frequency = cutoff * index as f64 / samples as f64;
        let value = combined_mtf(
            frequency,
            wavelength_m,
            f_number,
            pixel_aperture_m,
            projected_motion_blur_m,
        )?;
        if previous_value > 0.5 && value <= 0.5 {
            let mut low = previous_frequency;
            let mut high = frequency;
            for _ in 0..60 {
                let mid = (low + high) * 0.5;
                let mid_value = combined_mtf(
                    mid,
                    wavelength_m,
                    f_number,
                    pixel_aperture_m,
                    projected_motion_blur_m,
                )?;
                if mid_value > 0.5 {
                    low = mid;
                } else {
                    high = mid;
                }
            }
            return Ok(Some((low + high) * 0.5));
        }
        previous_frequency = frequency;
        previous_value = value;
    }
    Ok(None)
}

/// Evaluate an idealized optics/sampling/motion budget at sensor Nyquist.
///
/// None for pixel aperture assumes a full-fill pixel aperture equal to pitch.
/// The component-product MTF is a separable one-dimensional planning model.
/// Real digital camera performance should be measured using ISO 12233 SFR.
pub fn evaluate_sampling_budget(
    wavelength_m: f64,
    f_number: f64,
    pixel_pitch_m: f64,
    pixel_aperture_m: Option<f64>,
    projected_motion_blur_m: f64,
) -> Result<SamplingBudget, ImagingQualityError> {
    if !is_positive_finite(wavelength_m)
        || !is_positive_finite(f_number)
        || !is_positive_finite(pixel_pitch_m)
    {
        return Err(ImagingQualityError::InvalidPositiveFiniteInput);
    }
    if !is_nonnegative_finite(projected_motion_blur_m) {
        return Err(ImagingQualityError::InvalidNonnegativeFiniteInput);
    }
    let aperture = pixel_aperture_m.unwrap_or(pixel_pitch_m);
    if !is_positive_finite(aperture) {
        return Err(ImagingQualityError::InvalidPositiveFiniteInput);
    }
    if aperture > pixel_pitch_m {
        return Err(ImagingQualityError::PixelApertureExceedsPitch);
    }

    let cutoff = diffraction_cutoff_cycles_per_m(wavelength_m, f_number)?;
    let airy = airy_first_zero_radius_m(wavelength_m, f_number)?;
    let nyquist = pixel_nyquist_cycles_per_m(pixel_pitch_m)?;
    let ratio = nyquist / cutoff;
    if !is_positive_finite(ratio) {
        return Err(ImagingQualityError::InvalidPositiveFiniteInput);
    }
    let mtf_diffraction = diffraction_mtf(nyquist, wavelength_m, f_number)?;
    let mtf_pixel = pixel_aperture_mtf(nyquist, aperture)?;
    let mtf_motion = motion_blur_mtf(nyquist, projected_motion_blur_m)?;
    let mtf_combined = mtf_diffraction * mtf_pixel * mtf_motion;
    let sampling_regime = if ratio < 0.8 {
        SamplingRegime::SensorSamplingLimitedRelativeToDiffraction
    } else if ratio > 1.2 {
        SamplingRegime::DiffractionLimitedRelativeToSensorSampling
    } else {
        SamplingRegime::ApproximatelyBalanced
    };

    Ok(SamplingBudget {
        wavelength_m,
        f_number,
        pixel_pitch_m,
        pixel_aperture_m: aperture,
        projected_motion_blur_m,
        diffraction_cutoff_cycles_per_m: cutoff,
        airy_first_zero_radius_m: airy,
        pixel_nyquist_cycles_per_m: nyquist,
        nyquist_to_diffraction_cutoff_ratio: ratio,
        diffraction_mtf_at_nyquist: mtf_diffraction,
        pixel_aperture_mtf_at_nyquist: mtf_pixel,
        motion_blur_mtf_at_nyquist: mtf_motion,
        combined_mtf_at_nyquist: mtf_combined,
        mtf50_cycles_per_m: first_mtf50_crossing(
            wavelength_m,
            f_number,
            aperture,
            projected_motion_blur_m,
            cutoff,
        )?,
        sampling_regime,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diffraction_cutoff_and_airy_radius_match_closed_form() {
        let wavelength = 550e-9;
        let f_number = 4.0;
        let cutoff = diffraction_cutoff_cycles_per_m(wavelength, f_number).unwrap();
        let airy = airy_first_zero_radius_m(wavelength, f_number).unwrap();
        assert!((cutoff - 454_545.454_545_454_53).abs() < 1e-6);
        assert!((airy - 2.684e-6).abs() < 1e-15);
    }

    #[test]
    fn pixel_nyquist_is_inverse_double_pitch() {
        let got = pixel_nyquist_cycles_per_m(3.45e-6).unwrap();
        assert!((got - 144_927.536_231_884_06).abs() < 1e-8);
    }

    #[test]
    fn diffraction_mtf_has_correct_endpoints() {
        let cutoff = diffraction_cutoff_cycles_per_m(550e-9, 4.0).unwrap();
        assert!((diffraction_mtf(0.0, 550e-9, 4.0).unwrap() - 1.0).abs() < 1e-12);
        assert_eq!(diffraction_mtf(cutoff, 550e-9, 4.0).unwrap(), 0.0);
        assert_eq!(diffraction_mtf(2.0 * cutoff, 550e-9, 4.0).unwrap(), 0.0);
    }

    #[test]
    fn full_fill_pixel_aperture_at_nyquist_is_two_over_pi() {
        let pitch = 3.45e-6;
        let nyquist = pixel_nyquist_cycles_per_m(pitch).unwrap();
        assert!((pixel_aperture_mtf(nyquist, pitch).unwrap() - 2.0 / PI).abs() < 1e-12);
    }

    #[test]
    fn zero_motion_blur_has_unit_mtf() {
        assert_eq!(motion_blur_mtf(100_000.0, 0.0).unwrap(), 1.0);
    }

    #[test]
    fn one_pitch_motion_blur_at_nyquist_is_two_over_pi() {
        let pitch = 3.45e-6;
        let nyquist = pixel_nyquist_cycles_per_m(pitch).unwrap();
        assert!((motion_blur_mtf(nyquist, pitch).unwrap() - 2.0 / PI).abs() < 1e-12);
    }

    #[test]
    fn system_mtf_is_component_product() {
        let result = evaluate_sampling_budget(550e-9, 4.0, 3.45e-6, None, 5e-6).unwrap();
        let product = result.diffraction_mtf_at_nyquist
            * result.pixel_aperture_mtf_at_nyquist
            * result.motion_blur_mtf_at_nyquist;
        assert!((result.combined_mtf_at_nyquist - product).abs() < 1e-15);
    }

    #[test]
    fn aperture_defaults_to_full_fill_and_cannot_exceed_pitch() {
        let pitch = 3.45e-6;
        let result = evaluate_sampling_budget(550e-9, 4.0, pitch, None, 0.0).unwrap();
        assert_eq!(result.pixel_aperture_m, pitch);
        assert_eq!(
            evaluate_sampling_budget(550e-9, 4.0, pitch, Some(1.01 * pitch), 0.0),
            Err(ImagingQualityError::PixelApertureExceedsPitch)
        );
    }

    #[test]
    fn mtf50_is_finite_and_below_diffraction_cutoff() {
        let result = evaluate_sampling_budget(550e-9, 4.0, 3.45e-6, None, 5e-6).unwrap();
        let mtf50 = result.mtf50_cycles_per_m.unwrap();
        assert!(mtf50 > 0.0);
        assert!(mtf50 < result.diffraction_cutoff_cycles_per_m);
    }

    #[test]
    fn sampling_regime_is_explicit() {
        let sensor_limited = evaluate_sampling_budget(550e-9, 2.0, 8e-6, None, 0.0).unwrap();
        let diffraction_limited = evaluate_sampling_budget(550e-9, 16.0, 1e-6, None, 0.0).unwrap();
        assert_eq!(
            sensor_limited.sampling_regime,
            SamplingRegime::SensorSamplingLimitedRelativeToDiffraction
        );
        assert_eq!(
            diffraction_limited.sampling_regime,
            SamplingRegime::DiffractionLimitedRelativeToSensorSampling
        );
    }

    #[test]
    fn finite_inputs_that_overflow_derived_quantities_fail_closed() {
        assert_eq!(
            diffraction_cutoff_cycles_per_m(1e308, 1e308),
            Err(ImagingQualityError::InvalidPositiveFiniteInput)
        );
        assert_eq!(
            diffraction_cutoff_cycles_per_m(1e-308, 0.1),
            Err(ImagingQualityError::InvalidPositiveFiniteInput)
        );
        assert_eq!(
            pixel_nyquist_cycles_per_m(1e-320),
            Err(ImagingQualityError::InvalidPositiveFiniteInput)
        );
        assert_eq!(
            airy_first_zero_radius_m(1e308, 1e308),
            Err(ImagingQualityError::InvalidPositiveFiniteInput)
        );
    }

    #[test]
    fn overflowing_aperture_and_motion_products_fail_closed() {
        assert_eq!(
            pixel_aperture_mtf(1e308, 1e308),
            Err(ImagingQualityError::InvalidNonnegativeFiniteInput)
        );
        assert_eq!(
            motion_blur_mtf(1e308, 1e308),
            Err(ImagingQualityError::InvalidNonnegativeFiniteInput)
        );
    }

    #[test]
    fn invalid_inputs_fail_closed() {
        assert_eq!(
            evaluate_sampling_budget(0.0, 4.0, 3e-6, None, 0.0),
            Err(ImagingQualityError::InvalidPositiveFiniteInput)
        );
        assert_eq!(
            evaluate_sampling_budget(550e-9, 4.0, 3e-6, None, -1e-6),
            Err(ImagingQualityError::InvalidNonnegativeFiniteInput)
        );
        assert_eq!(
            diffraction_mtf(-1.0, 550e-9, 4.0),
            Err(ImagingQualityError::InvalidNonnegativeFiniteInput)
        );
    }
}
