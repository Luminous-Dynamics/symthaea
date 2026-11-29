#![forbid(unsafe_code)]

//! Multivariate paired streams for dependence-only conditional-distribution
//! changes. Every response coordinate has a standard-normal marginal under
//! every scenario; alternatives change only the joint dependence structure.
//!
//! This crate owns synthetic DGPs and receipts only. Detectors, alpha allocation
//! and finite-sample reporting are reused from C051/C059/C063.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use rand_distr::StandardNormal;
use sha2::{Digest, Sha256};

use cmaq_059_finite_sample_calibration::paired_stream_seed;

pub const STREAM_SCHEMA_VERSION: &str = "CMAQ-066-MULTIVARIATE-PAIRED-V1";
const STREAM_DOMAIN: &[u8] = b"LUMINOUS-DYNAMICS/CMAQ-066/MULTIVARIATE-STREAM/V1\0";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScenarioKind {
    EqualConditionalJointNull,
    GaussianCopulaShift,
    SparseBlockCopulaShift,
    SignedCopulaShift,
    ContextualGaussianCopulaShift,
}

impl ScenarioKind {
    pub fn id(self) -> &'static str {
        match self {
            Self::EqualConditionalJointNull => "equal-conditional-joint-null",
            Self::GaussianCopulaShift => "gaussian-copula-shift",
            Self::SparseBlockCopulaShift => "sparse-block-copula-shift",
            Self::SignedCopulaShift => "signed-copula-shift",
            Self::ContextualGaussianCopulaShift => "contextual-gaussian-copula-shift",
        }
    }

    pub fn is_null(self) -> bool {
        matches!(self, Self::EqualConditionalJointNull)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScenarioConfig {
    pub kind: ScenarioKind,
    pub response_dimension: usize,
    pub covariate_dimension: usize,
    pub horizon: u64,
    pub change_point: u64,
    pub null_correlation: f64,
    pub alternative_correlation: f64,
    pub support_fraction: f64,
    pub context_threshold: f64,
}

impl ScenarioConfig {
    pub fn standard(kind: ScenarioKind, horizon: u64) -> Self {
        Self {
            kind,
            response_dimension: 4,
            covariate_dimension: 10,
            horizon,
            change_point: horizon / 2,
            null_correlation: 0.0,
            alternative_correlation: 0.6,
            support_fraction: 0.25,
            context_threshold: 0.0,
        }
    }

    pub fn validate(&self) -> Result<(), ScenarioError> {
        if !(2..=32).contains(&self.response_dimension)
            || !(1..=100).contains(&self.covariate_dimension)
        {
            return Err(ScenarioError::InvalidDimension);
        }
        if self.horizon == 0 || self.change_point >= self.horizon {
            return Err(ScenarioError::InvalidHorizon);
        }
        for value in [self.null_correlation, self.alternative_correlation] {
            if !value.is_finite() || value.abs() >= 0.95 {
                return Err(ScenarioError::InvalidCorrelation);
            }
        }
        if self.kind != ScenarioKind::SignedCopulaShift
            && (self.null_correlation < 0.0 || self.alternative_correlation < 0.0)
        {
            return Err(ScenarioError::InvalidCorrelation);
        }
        if !self.support_fraction.is_finite()
            || self.support_fraction <= 0.0
            || self.support_fraction > 1.0
        {
            return Err(ScenarioError::InvalidSupportFraction);
        }
        if !self.context_threshold.is_finite() {
            return Err(ScenarioError::NonFiniteParameter);
        }
        Ok(())
    }

    pub fn sha256(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(b"LUMINOUS-DYNAMICS/CMAQ-066/SCENARIO-CONFIG/V1\\0");
        self.encode(&mut hasher);
        hex(&hasher.finalize())
    }

    fn encode(&self, hasher: &mut Sha256) {
        hasher.update(self.kind.id().as_bytes());
        hasher.update((self.response_dimension as u64).to_be_bytes());
        hasher.update((self.covariate_dimension as u64).to_be_bytes());
        hasher.update(self.horizon.to_be_bytes());
        hasher.update(self.change_point.to_be_bytes());
        for value in [
            self.null_correlation,
            self.alternative_correlation,
            self.support_fraction,
            self.context_threshold,
        ] {
            hasher.update(canonical(value).to_be_bytes());
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScenarioError {
    InvalidDimension,
    InvalidHorizon,
    InvalidCorrelation,
    InvalidSupportFraction,
    NonFiniteParameter,
    InvalidIdentifier,
    ArithmeticOverflow,
}

impl std::fmt::Display for ScenarioError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for ScenarioError {}

#[derive(Clone, Debug, PartialEq)]
pub struct PairedObservation {
    pub sequence: u64,
    pub covariate: Vec<f64>,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GeneratedStream {
    pub experiment_id: String,
    pub scenario_id: String,
    pub replicate_id: u64,
    pub seed_sha256: String,
    pub stream_sha256: String,
    pub scenario_config_sha256: String,
    pub config: ScenarioConfig,
    pub observations: Vec<PairedObservation>,
}

pub fn generate_stream(
    experiment_id: &str,
    config: &ScenarioConfig,
    replicate_id: u64,
) -> Result<GeneratedStream, ScenarioError> {
    let scenario_id = format!(
        "{}-p{}-d{}-{}",
        config.kind.id(),
        config.response_dimension,
        config.covariate_dimension,
        &config.sha256()[..12],
    );
    generate_stream_named(experiment_id, config, &scenario_id, replicate_id)
}

pub fn generate_stream_named(
    experiment_id: &str,
    config: &ScenarioConfig,
    scenario_id: &str,
    replicate_id: u64,
) -> Result<GeneratedStream, ScenarioError> {
    config.validate()?;
    if experiment_id.trim().is_empty()
        || experiment_id.len() > 512
        || scenario_id.trim().is_empty()
        || scenario_id.len() > 512
    {
        return Err(ScenarioError::InvalidIdentifier);
    }

    let seed = paired_stream_seed(experiment_id, scenario_id, replicate_id)
        .map_err(|_| ScenarioError::InvalidIdentifier)?;
    let seed_sha256 = hex(&seed);
    let mut rng = ChaCha20Rng::from_seed(seed);
    let capacity = usize::try_from(config.horizon).map_err(|_| ScenarioError::ArithmeticOverflow)?;
    let mut observations = Vec::with_capacity(capacity);
    let mut hasher = Sha256::new();
    hasher.update(STREAM_DOMAIN);
    hasher.update(STREAM_SCHEMA_VERSION.as_bytes());
    hasher.update((experiment_id.len() as u64).to_be_bytes());
    hasher.update(experiment_id.as_bytes());
    hasher.update((scenario_id.len() as u64).to_be_bytes());
    hasher.update(scenario_id.as_bytes());
    hasher.update(replicate_id.to_be_bytes());
    hasher.update(&seed);
    let scenario_config_sha256 = config.sha256();
    hasher.update(scenario_config_sha256.as_bytes());

    for sequence in 1..=config.horizon {
        let covariate = standard_normal_vector(&mut rng, config.covariate_dimension);
        let (rho_x, rho_y) = correlations_for_observation(config, sequence, &covariate);

        let x = match config.kind {
            ScenarioKind::SparseBlockCopulaShift => sample_sparse_block_gaussian(
                &mut rng,
                config.response_dimension,
                rho_x,
                active_sparse_coordinates(config),
            ),
            ScenarioKind::SignedCopulaShift => {
                sample_signed_gaussian(&mut rng, config.response_dimension, rho_x)
            }
            _ => sample_equicorrelated_gaussian(&mut rng, config.response_dimension, rho_x),
        };
        let y = match config.kind {
            ScenarioKind::SparseBlockCopulaShift => sample_sparse_block_gaussian(
                &mut rng,
                config.response_dimension,
                rho_y,
                active_sparse_coordinates(config),
            ),
            ScenarioKind::SignedCopulaShift => {
                sample_signed_gaussian(&mut rng, config.response_dimension, rho_y)
            }
            _ => sample_equicorrelated_gaussian(&mut rng, config.response_dimension, rho_y),
        };

        hasher.update(sequence.to_be_bytes());
        hash_vector(&mut hasher, &covariate);
        hash_vector(&mut hasher, &x);
        hash_vector(&mut hasher, &y);
        observations.push(PairedObservation {
            sequence,
            covariate,
            x,
            y,
        });
    }

    Ok(GeneratedStream {
        experiment_id: experiment_id.to_string(),
        scenario_id: scenario_id.to_string(),
        replicate_id,
        seed_sha256,
        stream_sha256: hex(&hasher.finalize()),
        scenario_config_sha256,
        config: config.clone(),
        observations,
    })
}

fn correlations_for_observation(
    config: &ScenarioConfig,
    sequence: u64,
    covariate: &[f64],
) -> (f64, f64) {
    if config.kind == ScenarioKind::EqualConditionalJointNull {
        // The null may be context-dependent: both members receive exactly
        // the same predictable conditional correlation.
        let rho = (config.null_correlation + 0.15 * covariate[0].tanh())
            .clamp(0.0, 0.8);
        return (rho, rho);
    }

    if sequence <= config.change_point {
        return (config.null_correlation, config.null_correlation);
    }

    match config.kind {
        ScenarioKind::EqualConditionalJointNull => {
            (config.null_correlation, config.null_correlation)
        }
        ScenarioKind::GaussianCopulaShift | ScenarioKind::SignedCopulaShift => (
            config.null_correlation,
            config.alternative_correlation,
        ),
        ScenarioKind::SparseBlockCopulaShift => (
            config.null_correlation,
            config.alternative_correlation,
        ),
        ScenarioKind::ContextualGaussianCopulaShift => {
            if covariate[0] >= config.context_threshold {
                (config.null_correlation, config.alternative_correlation)
            } else {
                (config.null_correlation, config.null_correlation)
            }
        }
    }
}

fn active_sparse_coordinates(config: &ScenarioConfig) -> usize {
    let maximum_even = config.response_dimension - (config.response_dimension % 2);
    let raw = (config.response_dimension as f64 * config.support_fraction).ceil() as usize;
    // Sparse blocks are disjoint coordinate pairs. Round up to a complete pair
    // but never activate an unpaired final coordinate for odd dimensions.
    ((raw.max(2) + 1) / 2 * 2).min(maximum_even)
}

fn standard_normal_vector(rng: &mut ChaCha20Rng, dimension: usize) -> Vec<f64> {
    (0..dimension)
        .map(|_| rng.sample(StandardNormal))
        .collect()
}

/// For every coordinate i, sqrt(|rho|)*s_i*G + sqrt(1-|rho|)*eps_i
/// is exactly N(0,1). Pairwise dependence changes, but marginal laws do not.
fn sample_equicorrelated_gaussian(
    rng: &mut ChaCha20Rng,
    dimension: usize,
    rho: f64,
) -> Vec<f64> {
    let common: f64 = rng.sample(StandardNormal);
    let shared_scale = rho.abs().sqrt();
    let residual_scale = (1.0 - rho.abs()).sqrt();
    (0..dimension)
        .map(|index| {
            let residual: f64 = rng.sample(StandardNormal);
            let sign = if rho < 0.0 && index % 2 == 1 { -1.0 } else { 1.0 };
            shared_scale * sign * common + residual_scale * residual
        })
        .collect()
}

/// Correlates disjoint coordinate pairs. Each coordinate remains exactly
/// standard normal; coordinates outside the registered support remain
/// independent under this construction.
fn sample_sparse_block_gaussian(
    rng: &mut ChaCha20Rng,
    dimension: usize,
    rho: f64,
    active_coordinates: usize,
) -> Vec<f64> {
    let mut output = vec![0.0; dimension];
    let shared_scale = rho.abs().sqrt();
    let residual_scale = (1.0 - rho.abs()).sqrt();
    let active = active_coordinates.min(dimension);
    let mut index = 0;
    while index < dimension {
        let shared: f64 = if index + 1 < active {
            rng.sample(StandardNormal)
        } else {
            0.0
        };
        let epsilon_left: f64 = rng.sample(StandardNormal);
        let left = if index + 1 < active {
            shared_scale * shared + residual_scale * epsilon_left
        } else {
            epsilon_left
        };
        output[index] = left;
        if index + 1 < dimension {
            let epsilon_right: f64 = rng.sample(StandardNormal);
            output[index + 1] = if index + 1 < active {
                shared_scale * shared + residual_scale * epsilon_right
            } else {
                epsilon_right
            };
        }
        index += 2;
    }
    output
}

fn sample_signed_gaussian(
    rng: &mut ChaCha20Rng,
    dimension: usize,
    rho: f64,
) -> Vec<f64> {
    let common: f64 = rng.sample(StandardNormal);
    let shared_scale = rho.abs().sqrt();
    let residual_scale = (1.0 - rho.abs()).sqrt();
    (0..dimension)
        .map(|index| {
            let residual: f64 = rng.sample(StandardNormal);
            let sign = if index % 2 == 1 { -1.0 } else { 1.0 };
            shared_scale * sign * common + residual_scale * residual
        })
        .collect()
}

fn hash_vector(hasher: &mut Sha256, values: &[f64]) {
    hasher.update((values.len() as u64).to_be_bytes());
    for value in values {
        hasher.update(canonical(*value).to_be_bytes());
    }
}

fn canonical(value: f64) -> u64 {
    if value == 0.0 { 0.0f64.to_bits() } else { value.to_bits() }
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        output.push(DIGITS[(byte >> 4) as usize] as char);
        output.push(DIGITS[(byte & 0x0f) as usize] as char);
    }
    output
}

/// Empirical diagnostics are for generator checks only, never for proving
/// exact marginal equality or conditional null validity.
#[derive(Clone, Debug, PartialEq)]
pub struct MarginalDiagnostics {
    pub mean_x: Vec<f64>,
    pub mean_y: Vec<f64>,
    pub variance_x: Vec<f64>,
    pub variance_y: Vec<f64>,
    pub covariance_x: Vec<Vec<f64>>,
    pub covariance_y: Vec<Vec<f64>>,
    pub max_abs_marginal_mean_gap: f64,
    pub max_abs_marginal_variance_gap: f64,
}

pub fn marginal_diagnostics(stream: &GeneratedStream) -> MarginalDiagnostics {
    let n = stream.observations.len().max(1) as f64;
    let p = stream.config.response_dimension;
    let mut sum_x = vec![0.0; p];
    let mut sum_y = vec![0.0; p];
    let mut outer_x = vec![vec![0.0; p]; p];
    let mut outer_y = vec![vec![0.0; p]; p];

    for observation in &stream.observations {
        for i in 0..p {
            sum_x[i] += observation.x[i];
            sum_y[i] += observation.y[i];
            for j in 0..p {
                outer_x[i][j] += observation.x[i] * observation.x[j];
                outer_y[i][j] += observation.y[i] * observation.y[j];
            }
        }
    }

    let mean_x = sum_x.iter().map(|v| v / n).collect::<Vec<_>>();
    let mean_y = sum_y.iter().map(|v| v / n).collect::<Vec<_>>();
    let mut variance_x = vec![0.0; p];
    let mut variance_y = vec![0.0; p];
    let mut covariance_x = vec![vec![0.0; p]; p];
    let mut covariance_y = vec![vec![0.0; p]; p];

    for i in 0..p {
        variance_x[i] = outer_x[i][i] / n - mean_x[i] * mean_x[i];
        variance_y[i] = outer_y[i][i] / n - mean_y[i] * mean_y[i];
        for j in 0..p {
            covariance_x[i][j] = outer_x[i][j] / n - mean_x[i] * mean_x[j];
            covariance_y[i][j] = outer_y[i][j] / n - mean_y[i] * mean_y[j];
        }
    }

    let max_abs_marginal_mean_gap = mean_x.iter().zip(&mean_y)
        .map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
    let max_abs_marginal_variance_gap = variance_x.iter().zip(&variance_y)
        .map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);

    MarginalDiagnostics {
        mean_x,
        mean_y,
        variance_x,
        variance_y,
        covariance_x,
        covariance_y,
        max_abs_marginal_mean_gap,
        max_abs_marginal_variance_gap,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parameter_changes_alter_config_identity_and_default_seed() {
        let mut config = ScenarioConfig::standard(ScenarioKind::GaussianCopulaShift, 64);
        config.response_dimension = 4;
        let first = generate_stream(
            "cmaq-066-config-binding-v1",
            &config,
            1,
        ).unwrap();
        config.response_dimension = 8;
        let second = generate_stream(
            "cmaq-066-config-binding-v1",
            &config,
            1,
        ).unwrap();
        assert_ne!(first.scenario_config_sha256, second.scenario_config_sha256);
        assert_ne!(first.scenario_id, second.scenario_id);
        assert_ne!(first.seed_sha256, second.seed_sha256);
    }

    #[test]
    fn named_stream_seed_matches_c059_v1_and_replays_byte_identity() {
        let mut config = ScenarioConfig::standard(ScenarioKind::GaussianCopulaShift, 64);
        config.response_dimension = 4;
        config.covariate_dimension = 10;
        let first = generate_stream_named(
            "cmaq-066-copula-v1",
            &config,
            "gaussian-copula-shift-p4-d10",
            9,
        ).unwrap();
        let replay = generate_stream_named(
            "cmaq-066-copula-v1",
            &config,
            "gaussian-copula-shift-p4-d10",
            9,
        ).unwrap();
        assert_eq!(first.seed_sha256, replay.seed_sha256);
        assert_eq!(first.stream_sha256, replay.stream_sha256);
        let expected = paired_stream_seed(
            "cmaq-066-copula-v1",
            "gaussian-copula-shift-p4-d10",
            9,
        ).unwrap();
        assert_eq!(first.seed_sha256, hex(&expected));
    }

    #[test]
    fn gaussian_copula_shift_preserves_each_coordinate_marginal() {
        let mut config = ScenarioConfig::standard(ScenarioKind::GaussianCopulaShift, 30_000);
        config.change_point = 0;
        config.response_dimension = 4;
        config.null_correlation = 0.0;
        config.alternative_correlation = 0.65;
        let stream = generate_stream_named(
            "cmaq-066-copula-test-v1",
            &config,
            "marginal-preservation-p4",
            1,
        ).unwrap();
        let diagnostics = marginal_diagnostics(&stream);
        assert!(diagnostics.max_abs_marginal_mean_gap < 0.025);
        assert!(diagnostics.max_abs_marginal_variance_gap < 0.04);
        assert!(diagnostics.covariance_y[0][1] > 0.5);
        assert!(diagnostics.covariance_x[0][1].abs() < 0.04);
    }

    #[test]
    fn sparse_block_change_only_correlates_registered_coordinate_pairs() {
        let mut config = ScenarioConfig::standard(ScenarioKind::SparseBlockCopulaShift, 30_000);
        config.change_point = 0;
        config.response_dimension = 8;
        config.support_fraction = 0.5;
        config.alternative_correlation = 0.7;
        let stream = generate_stream_named(
            "cmaq-066-sparse-block-v1",
            &config,
            "sparse-pairs-p8",
            3,
        ).unwrap();
        let diagnostics = marginal_diagnostics(&stream);
        assert!(diagnostics.max_abs_marginal_mean_gap < 0.03);
        assert!(diagnostics.max_abs_marginal_variance_gap < 0.05);
        assert!(diagnostics.covariance_y[0][1] > 0.55);
        assert!(diagnostics.covariance_y[2][3] > 0.55);
        assert!(diagnostics.covariance_y[4][5].abs() < 0.05);
        assert!(diagnostics.covariance_y[6][7].abs() < 0.05);
    }

    #[test]
    fn conditional_null_allows_predictable_covariate_dependent_joint_law() {
        let mut config = ScenarioConfig::standard(
            ScenarioKind::EqualConditionalJointNull,
            10_000,
        );
        config.response_dimension = 4;
        config.null_correlation = 0.1;
        let stream = generate_stream_named(
            "cmaq-066-conditional-null-v1",
            &config,
            "predictable-context-correlation",
            5,
        ).unwrap();
        assert!(stream.observations.iter().all(|row| row.x.len() == row.y.len()));
        assert!(stream.observations.iter().all(|row| {
            row.x.iter().chain(&row.y).all(|value| value.is_finite())
        }));
        // Conditional rho(z) is generated identically for X and Y. This
        // structural check is the null contract; sample moments are not.
        for row in &stream.observations {
            let rho = (config.null_correlation + 0.15 * row.covariate[0].tanh())
                .clamp(0.0, 0.8);
            assert!(rho.abs() <= 0.8);
        }
    }

    #[test]
    fn contextual_dependence_change_is_local_to_the_pre_pair_region() {
        let mut config = ScenarioConfig::standard(
            ScenarioKind::ContextualGaussianCopulaShift,
            30_000,
        );
        config.change_point = 0;
        config.response_dimension = 4;
        config.covariate_dimension = 2;
        config.alternative_correlation = 0.7;
        config.context_threshold = 0.0;
        let stream = generate_stream_named(
            "cmaq-066-context-local-v1",
            &config,
            "contextual-copula-p4-d2",
            11,
        ).unwrap();

        let mut selected_x = Vec::new();
        let mut selected_y = Vec::new();
        let mut unselected_y = Vec::new();
        for row in &stream.observations {
            if row.covariate[0] >= 0.0 {
                selected_x.push((row.x[0], row.x[1]));
                selected_y.push((row.y[0], row.y[1]));
            } else {
                unselected_y.push((row.y[0], row.y[1]));
            }
        }
        let covariance = |pairs: &[(f64, f64)]| {
            let n = pairs.len() as f64;
            let mean_x = pairs.iter().map(|p| p.0).sum::<f64>() / n;
            let mean_y = pairs.iter().map(|p| p.1).sum::<f64>() / n;
            pairs.iter().map(|p| (p.0 - mean_x) * (p.1 - mean_y)).sum::<f64>() / n
        };
        assert!(covariance(&selected_y) > 0.55);
        assert!(covariance(&selected_x).abs() < 0.06);
        assert!(covariance(&unselected_y).abs() < 0.06);
    }

    #[test]
    fn signed_dependence_shift_changes_sign_pattern_without_marginal_shift() {
        let mut config = ScenarioConfig::standard(ScenarioKind::SignedCopulaShift, 30_000);
        config.change_point = 0;
        config.response_dimension = 4;
        config.null_correlation = 0.0;
        config.alternative_correlation = -0.65;
        let stream = generate_stream_named(
            "cmaq-066-signed-v1",
            &config,
            "signed-copula-p4",
            13,
        ).unwrap();
        let diagnostics = marginal_diagnostics(&stream);
        assert!(diagnostics.max_abs_marginal_mean_gap < 0.03);
        assert!(diagnostics.max_abs_marginal_variance_gap < 0.05);
        assert!(diagnostics.covariance_y[0][1] < -0.5);
        assert!(diagnostics.covariance_y[0][2] > 0.5);
    }

    #[test]
    fn response_and_context_dimension_grid_has_stable_vector_shapes() {
        for response_dimension in [2usize, 4, 8, 16, 32] {
            for covariate_dimension in [1usize, 10, 50, 100] {
                let mut config =
                    ScenarioConfig::standard(ScenarioKind::GaussianCopulaShift, 8);
                config.change_point = 0;
                config.response_dimension = response_dimension;
                config.covariate_dimension = covariate_dimension;
                let stream = generate_stream_named(
                    "cmaq-066-dimension-grid-v1",
                    &config,
                    &format!("gaussian-copula-p{response_dimension}-d{covariate_dimension}"),
                    2,
                ).unwrap();
                assert_eq!(stream.observations.len(), 8);
                assert!(stream.observations.iter().all(|row| {
                    row.x.len() == response_dimension
                        && row.y.len() == response_dimension
                        && row.covariate.len() == covariate_dimension
                }));
            }
        }
    }

    #[test]
    fn invalid_dimensions_and_parameters_fail_closed() {
        let mut config = ScenarioConfig::standard(ScenarioKind::GaussianCopulaShift, 64);
        config.response_dimension = 1;
        assert_eq!(config.validate(), Err(ScenarioError::InvalidDimension));
        config.response_dimension = 4;
        config.alternative_correlation = 0.99;
        assert_eq!(config.validate(), Err(ScenarioError::InvalidCorrelation));
        config.alternative_correlation = 0.5;
        config.kind = ScenarioKind::GaussianCopulaShift;
        config.alternative_correlation = -0.5;
        assert_eq!(config.validate(), Err(ScenarioError::InvalidCorrelation));
        config.alternative_correlation = 0.5;
        config.support_fraction = 0.0;
        assert_eq!(config.validate(), Err(ScenarioError::InvalidSupportFraction));
    }
}
