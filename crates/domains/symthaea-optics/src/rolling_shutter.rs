// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Row-wise rolling-shutter exposure timing and first-order motion covariance.
//!
//! This constant image-plane velocity model is a timing/calibration primitive,
//! not a full rolling-shutter pose estimator. Sensor-specific blanking,
//! nonuniform line clocks, acceleration, rotation, nonlinear ISP and depth
//! effects are outside scope.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RollingShutterError {
    InvalidFiniteInput,
    InvalidNonnegativeFiniteInput,
    InvalidPositiveFiniteInput,
    InvalidImageHeight,
    RowOutsideSensor,
    SingularRowTimeMapping,
    ProjectedRowOutsideSensor,
    CovarianceNotPositiveSemidefinite,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScanDirection {
    TopToBottom,
    BottomToTop,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RollingShutterConfig {
    pub frame_start_s: f64,
    pub image_height_px: usize,
    pub line_period_s: f64,
    pub exposure_s: f64,
    pub scan_direction: ScanDirection,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RollingShutterObservation {
    pub x_px: f64,
    pub y_px: f64,
    pub row_mid_time_s: f64,
    pub row_scan_index: f64,
}

fn finite(value: f64) -> bool {
    value.is_finite()
}

fn nonnegative_finite(value: f64) -> bool {
    finite(value) && value >= 0.0
}

fn positive_finite(value: f64) -> bool {
    finite(value) && value > 0.0
}

impl RollingShutterConfig {
    pub fn new(
        frame_start_s: f64,
        image_height_px: usize,
        line_period_s: f64,
        exposure_s: f64,
        scan_direction: ScanDirection,
    ) -> Result<Self, RollingShutterError> {
        if !finite(frame_start_s) {
            return Err(RollingShutterError::InvalidFiniteInput);
        }
        if image_height_px < 2 {
            return Err(RollingShutterError::InvalidImageHeight);
        }
        if !nonnegative_finite(line_period_s) {
            return Err(RollingShutterError::InvalidNonnegativeFiniteInput);
        }
        if !positive_finite(exposure_s) {
            return Err(RollingShutterError::InvalidPositiveFiniteInput);
        }
        let readout_span = (image_height_px - 1) as f64 * line_period_s;
        let first_mid_time = frame_start_s + 0.5 * exposure_s;
        let last_mid_time = first_mid_time + readout_span;
        if !finite(readout_span) || !finite(first_mid_time) || !finite(last_mid_time) {
            return Err(RollingShutterError::InvalidFiniteInput);
        }
        Ok(Self {
            frame_start_s,
            image_height_px,
            line_period_s,
            exposure_s,
            scan_direction,
        })
    }

    pub fn scan_index(&self, row: f64) -> Result<f64, RollingShutterError> {
        if !finite(row) {
            return Err(RollingShutterError::InvalidFiniteInput);
        }
        let last = (self.image_height_px - 1) as f64;
        if row < 0.0 || row > last {
            return Err(RollingShutterError::RowOutsideSensor);
        }
        Ok(match self.scan_direction {
            ScanDirection::TopToBottom => row,
            ScanDirection::BottomToTop => last - row,
        })
    }

    pub fn first_row_mid_time_s(&self) -> f64 {
        self.frame_start_s + 0.5 * self.exposure_s
    }

    pub fn row_mid_exposure_time_s(
        &self,
        row: f64,
    ) -> Result<f64, RollingShutterError> {
        let scan_index = self.scan_index(row)?;
        let timestamp =
            self.frame_start_s + scan_index * self.line_period_s + 0.5 * self.exposure_s;
        if !finite(timestamp) {
            return Err(RollingShutterError::InvalidFiniteInput);
        }
        Ok(timestamp)
    }

    pub fn readout_span_s(&self) -> f64 {
        (self.image_height_px - 1) as f64 * self.line_period_s
    }
}

/// Solve the row/time circularity for constant image-plane velocity.
///
/// The reference time is the midpoint of the first scanned row. Image y is
/// expressed in pixel coordinates increasing downward, regardless of scan
/// direction. This is not a substitute for continuous-time pose estimation
/// when acceleration, camera rotation or depth-dependent motion matters.
pub fn project_constant_velocity(
    x_reference_px: f64,
    y_reference_px: f64,
    velocity_x_px_s: f64,
    velocity_y_px_s: f64,
    config: RollingShutterConfig,
) -> Result<RollingShutterObservation, RollingShutterError> {
    if ![
        x_reference_px,
        y_reference_px,
        velocity_x_px_s,
        velocity_y_px_s,
    ]
    .into_iter()
    .all(finite)
    {
        return Err(RollingShutterError::InvalidFiniteInput);
    }

    let a = velocity_y_px_s * config.line_period_s;
    if !finite(a) {
        return Err(RollingShutterError::InvalidFiniteInput);
    }
    let last = (config.image_height_px - 1) as f64;
    let denominator = match config.scan_direction {
        ScanDirection::TopToBottom => 1.0 - a,
        ScanDirection::BottomToTop => 1.0 + a,
    };
    if !finite(denominator) || denominator.abs() < 1.0e-12 {
        return Err(RollingShutterError::SingularRowTimeMapping);
    }

    let y_observed = match config.scan_direction {
        ScanDirection::TopToBottom => y_reference_px / denominator,
        ScanDirection::BottomToTop => (y_reference_px + a * last) / denominator,
    };
    if !finite(y_observed) {
        return Err(RollingShutterError::InvalidFiniteInput);
    }
    if y_observed < 0.0 || y_observed > last {
        return Err(RollingShutterError::ProjectedRowOutsideSensor);
    }

    let row_scan_index = config.scan_index(y_observed)?;
    let time_offset = row_scan_index * config.line_period_s;
    let x_observed = x_reference_px + velocity_x_px_s * time_offset;
    let row_mid_time_s = config.first_row_mid_time_s() + time_offset;
    if !finite(x_observed) || !finite(row_mid_time_s) {
        return Err(RollingShutterError::InvalidFiniteInput);
    }

    Ok(RollingShutterObservation {
        x_px: x_observed,
        y_px: y_observed,
        row_mid_time_s,
        row_scan_index,
    })
}

/// Correct an image point from its row timestamp to a common reference time.
pub fn correct_point_to_reference_time(
    x_observed_px: f64,
    y_observed_px: f64,
    velocity_x_px_s: f64,
    velocity_y_px_s: f64,
    observed_time_s: f64,
    reference_time_s: f64,
) -> Result<(f64, f64), RollingShutterError> {
    if ![
        x_observed_px,
        y_observed_px,
        velocity_x_px_s,
        velocity_y_px_s,
        observed_time_s,
        reference_time_s,
    ]
    .into_iter()
    .all(finite)
    {
        return Err(RollingShutterError::InvalidFiniteInput);
    }
    let delta = observed_time_s - reference_time_s;
    let x = x_observed_px - velocity_x_px_s * delta;
    let y = y_observed_px - velocity_y_px_s * delta;
    if !finite(x) || !finite(y) {
        return Err(RollingShutterError::InvalidFiniteInput);
    }
    Ok((x, y))
}

/// Combine independent clock-offset, line-period and exposure-duration terms.
pub fn row_time_standard_uncertainty_s(
    row_scan_index: f64,
    clock_offset_std_s: f64,
    line_period_std_s: f64,
    exposure_duration_std_s: f64,
) -> Result<f64, RollingShutterError> {
    if !nonnegative_finite(row_scan_index)
        || !nonnegative_finite(clock_offset_std_s)
        || !nonnegative_finite(line_period_std_s)
        || !nonnegative_finite(exposure_duration_std_s)
    {
        return Err(RollingShutterError::InvalidNonnegativeFiniteInput);
    }
    let a = clock_offset_std_s;
    let b = row_scan_index * line_period_std_s;
    let c = 0.5 * exposure_duration_std_s;
    let variance = a * a + b * b + c * c;
    if !finite(variance) {
        return Err(RollingShutterError::InvalidFiniteInput);
    }
    let sigma = variance.sqrt();
    if !finite(sigma) {
        return Err(RollingShutterError::InvalidFiniteInput);
    }
    Ok(sigma)
}

/// Add first-order temporal covariance sigma_t^2 * v * v^T to pixel covariance.
///
/// The pixel covariance must be positive semidefinite. The returned tuple is
/// (xx, xy, yy). Independence between timing and pixel-localization error is
/// assumed; correlated timing/calibration/motion errors need a joint model.
pub fn add_timing_uncertainty_to_pixel_covariance(
    covariance_xx_px2: f64,
    covariance_xy_px2: f64,
    covariance_yy_px2: f64,
    velocity_x_px_s: f64,
    velocity_y_px_s: f64,
    time_std_s: f64,
) -> Result<(f64, f64, f64), RollingShutterError> {
    let inputs = [
        covariance_xx_px2,
        covariance_xy_px2,
        covariance_yy_px2,
        velocity_x_px_s,
        velocity_y_px_s,
        time_std_s,
    ];
    if !inputs.into_iter().all(finite) {
        return Err(RollingShutterError::InvalidFiniteInput);
    }
    if time_std_s < 0.0 {
        return Err(RollingShutterError::InvalidNonnegativeFiniteInput);
    }
    let determinant = covariance_xx_px2 * covariance_yy_px2
        - covariance_xy_px2 * covariance_xy_px2;
    let scale = (covariance_xx_px2 * covariance_yy_px2)
        .abs()
        .max((covariance_xy_px2 * covariance_xy_px2).abs())
        .max(1.0);
    if !finite(determinant) || !finite(scale) {
        return Err(RollingShutterError::InvalidFiniteInput);
    }
    if covariance_xx_px2 < 0.0
        || covariance_yy_px2 < 0.0
        || determinant < -1.0e-12 * scale
    {
        return Err(RollingShutterError::CovarianceNotPositiveSemidefinite);
    }

    let variance = time_std_s * time_std_s;
    let xx = covariance_xx_px2 + variance * velocity_x_px_s * velocity_x_px_s;
    let xy = covariance_xy_px2 + variance * velocity_x_px_s * velocity_y_px_s;
    let yy = covariance_yy_px2 + variance * velocity_y_px_s * velocity_y_px_s;
    if !finite(xx) || !finite(xy) || !finite(yy) {
        return Err(RollingShutterError::InvalidFiniteInput);
    }
    Ok((xx, xy, yy))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(direction: ScanDirection) -> RollingShutterConfig {
        RollingShutterConfig::new(10.0, 100, 10e-6, 100e-6, direction).unwrap()
    }

    #[test]
    fn first_and_last_row_midpoint_times_are_distinct() {
        let camera = config(ScanDirection::TopToBottom);
        assert!((camera.row_mid_exposure_time_s(0.0).unwrap() - 10.00005).abs() < 1e-12);
        assert!((camera.row_mid_exposure_time_s(99.0).unwrap() - 10.00104).abs() < 1e-12);
        assert!((camera.readout_span_s() - 990e-6).abs() < 1e-15);
    }

    #[test]
    fn reverse_scan_reverses_row_timestamp_order() {
        let camera = config(ScanDirection::BottomToTop);
        assert!((camera.row_mid_exposure_time_s(99.0).unwrap() - camera.first_row_mid_time_s()).abs() < 1e-12);
        assert!((camera.row_mid_exposure_time_s(0.0).unwrap() - 10.00104).abs() < 1e-12);
    }

    #[test]
    fn stationary_scene_has_no_geometric_distortion() {
        let observation = project_constant_velocity(100.0, 40.0, 0.0, 0.0, config(ScanDirection::TopToBottom)).unwrap();
        assert_eq!((observation.x_px, observation.y_px), (100.0, 40.0));
    }

    #[test]
    fn vertical_motion_uses_implicit_row_time_solution() {
        let camera = config(ScanDirection::TopToBottom);
        let observation = project_constant_velocity(50.0, 40.0, 20_000.0, 1_000.0, camera).unwrap();
        let expected_y = 40.0 / (1.0 - 1_000.0 * camera.line_period_s);
        assert!((observation.y_px - expected_y).abs() < 1e-12);
        assert!((observation.x_px - (50.0 + 20_000.0 * camera.line_period_s * expected_y)).abs() < 1e-12);
    }

    #[test]
    fn bottom_up_scan_uses_reversed_implicit_solution() {
        let camera = config(ScanDirection::BottomToTop);
        let a = 1_000.0 * camera.line_period_s;
        let observation = project_constant_velocity(50.0, 40.0, 0.0, 1_000.0, camera).unwrap();
        let expected_y = (40.0 + a * 99.0) / (1.0 + a);
        assert!((observation.y_px - expected_y).abs() < 1e-12);
    }

    #[test]
    fn constant_velocity_correction_recovers_reference_position() {
        let camera = config(ScanDirection::TopToBottom);
        let observation = project_constant_velocity(50.0, 40.0, 20_000.0, 1_000.0, camera).unwrap();
        let corrected = correct_point_to_reference_time(
            observation.x_px,
            observation.y_px,
            20_000.0,
            1_000.0,
            observation.row_mid_time_s,
            camera.first_row_mid_time_s(),
        ).unwrap();
        assert!((corrected.0 - 50.0).abs() < 1e-10);
        assert!((corrected.1 - 40.0).abs() < 1e-10);
    }

    #[test]
    fn row_time_uncertainty_combines_independent_terms() {
        let got = row_time_standard_uncertainty_s(10.0, 1e-6, 2e-8, 2e-6).unwrap();
        let expected = (1e-12_f64 + 4e-14 + 1e-12).sqrt();
        assert!((got - expected).abs() < 1e-18);
    }

    #[test]
    fn timing_covariance_adds_rank_one_motion_term() {
        let result = add_timing_uncertainty_to_pixel_covariance(1.0, 0.2, 2.0, 3.0, 4.0, 0.5).unwrap();
        assert!((result.0 - 3.25).abs() < 1e-12);
        assert!((result.1 - 3.2).abs() < 1e-12);
        assert!((result.2 - 6.0).abs() < 1e-12);
    }

    #[test]
    fn zero_timing_uncertainty_preserves_pixel_covariance() {
        assert_eq!(
            add_timing_uncertainty_to_pixel_covariance(1.0, 0.2, 2.0, 3.0, 4.0, 0.0).unwrap(),
            (1.0, 0.2, 2.0)
        );
    }

    #[test]
    fn singular_row_mapping_is_rejected() {
        assert_eq!(
            project_constant_velocity(50.0, 40.0, 0.0, 100_000.0, config(ScanDirection::TopToBottom)),
            Err(RollingShutterError::SingularRowTimeMapping)
        );
    }

    #[test]
    fn projected_rows_outside_sensor_are_rejected() {
        assert_eq!(
            project_constant_velocity(50.0, 99.0, 0.0, 2_000.0, config(ScanDirection::TopToBottom)),
            Err(RollingShutterError::ProjectedRowOutsideSensor)
        );
    }

    #[test]
    fn finite_configuration_inputs_with_derived_overflow_fail_closed() {
        assert_eq!(
            RollingShutterConfig::new(0.0, 100, 1e308, 1e-6, ScanDirection::TopToBottom),
            Err(RollingShutterError::InvalidFiniteInput)
        );
        assert_eq!(
            RollingShutterConfig::new(1.7e308, 100, 1e-6, 1e308, ScanDirection::TopToBottom),
            Err(RollingShutterError::InvalidFiniteInput)
        );
    }

    #[test]
    fn invalid_covariance_and_configuration_fail_closed() {
        assert_eq!(
            add_timing_uncertainty_to_pixel_covariance(1.0, 2.0, 1.0, 1.0, 1.0, 0.1),
            Err(RollingShutterError::CovarianceNotPositiveSemidefinite)
        );
        assert_eq!(
            RollingShutterConfig::new(0.0, 1, 1e-6, 1e-5, ScanDirection::TopToBottom),
            Err(RollingShutterError::InvalidImageHeight)
        );
        assert_eq!(
            RollingShutterConfig::new(0.0, 100, -1e-6, 1e-5, ScanDirection::TopToBottom),
            Err(RollingShutterError::InvalidNonnegativeFiniteInput)
        );
    }
}
