#![forbid(unsafe_code)]

//! Matched-stream Monte Carlo comparison of C058 and the SCPT reference arm.
//!
//! This runner writes raw per-replicate outcomes and aggregate exact intervals.
//! It is a reproducible benchmark instrument, not an independent validation
//! that synthetic paths satisfy external data-generating assumptions.

use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

use cmaq_046_convex_target_approachability::BoxTarget;
use cmaq_048_fourier_kernel_approachability::FourierFeatureMap;
use cmaq_053_compositional_risk_budget::{FleetBudgetPlan, FleetScope, Rational};
use cmaq_054_evidence_adaptive_kernel_family::KernelExpertConfig;
use cmaq_056_typed_null_manifest::{KernelFamilyManifest, NullCalibration, TypedRiskPlan};
use cmaq_058_exact_restart_renewal::CapitalRestartRenewalMonitor;
use cmaq_059_finite_sample_calibration::scenarios::{
    ScenarioConfig, ScenarioKind, generate_stream_named,
};
use cmaq_059_finite_sample_calibration::scpt::{ScptReferenceMonitor, median_heuristic_sigma};
use cmaq_059_finite_sample_calibration::{
    DetectionTrial, NullCalibrationCell, clopper_pearson, paired_stream_seed,
    summarize_detection_trials, summarize_null_family,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use rand_distr::StandardNormal;
use sha2::{Digest, Sha256};

const HASH_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const HASH_B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
const HASH_C: &str = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
const HASH_D: &str = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";
const HASH_E: &str = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee";
const HASH_F: &str = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
const EXPERIMENT_ID: &str = "cmaq-059-matched-scpt-c058-v1";

#[derive(Clone, Copy, Debug)]
enum Arm {
    Cmaq058,
    ScptFixedBandwidth,
}
impl Arm {
    fn name(self) -> &'static str {
        match self {
            Self::Cmaq058 => "CMAQ-058-capital-only",
            Self::ScptFixedBandwidth => "SCPT-fixed-bandwidth",
        }
    }
}

#[derive(Clone, Debug)]
struct ArmOutcome {
    first_alarm: Option<u64>,
    feature_coordinates: u64,
    kernel_evaluations: u64,
    knn_distance_coordinates: u64,
    knn_sort_comparisons: u64,
    /// Scalar input-coordinate products used by the Fourier-map dot products.
    feature_map_input_coordinates: u64,
    update_latencies_ns: Vec<u64>,
    update_latency_p99_ns: u64,
}

fn hex_digest(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        output.push(DIGITS[(byte >> 4) as usize] as char);
        output.push(DIGITS[(byte & 0x0f) as usize] as char);
    }
    output
}

fn frequency_digest(domain: &[u8], frequencies: &[f64]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(domain);
    hasher.update((frequencies.len() as u64).to_be_bytes());
    for value in frequencies {
        hasher.update(
            (if *value == 0.0 { 0.0f64 } else { *value })
                .to_bits()
                .to_be_bytes(),
        );
    }
    hex_digest(&hasher.finalize())
}

/// Eight independently seeded covariate projections crossed with two response
/// frequencies provide a bounded 16-expert family at every registered input
/// dimension. Each expert still has a four-coordinate product feature target.
fn configs(covariate_dimension: usize) -> Result<Vec<KernelExpertConfig>, Box<dyn Error>> {
    let target = BoxTarget::new(vec![-0.01; 4], vec![0.01; 4])?;
    let response_maps = [("low", 0.5, HASH_A, HASH_E), ("high", 2.0, HASH_D, HASH_F)];
    let mut configurations = Vec::with_capacity(16);

    for projection in 0..8usize {
        let selector = format!("dimension-{covariate_dimension}-projection-{projection}");
        let seed = paired_stream_seed("cmaq-059-covariate-rff-v1", &selector, 0)?;
        let mut rng = ChaCha20Rng::from_seed(seed);
        // The synthetic covariates are coordinate-standardized. Scaling
        // omega by 1/sqrt(d) keeps the projected frequency variance and
        // typical phase magnitude comparable as context dimension grows.
        let frequency_scale = 1.0 / (covariate_dimension as f64).sqrt();
        let frequency: Vec<f64> = (0..covariate_dimension)
            .map(|_| {
                let sample: f64 = rng.sample(StandardNormal);
                sample * frequency_scale
            })
            .collect();
        let map_digest = frequency_digest(
            b"LUMINOUS-DYNAMICS/CMAQ-059/COVARIATE-RFF-MAP/V1\0",
            &frequency,
        );
        let source_digest = hex_digest(&seed);

        for (response_id, response_frequency, response_map_sha, response_reference_sha) in
            response_maps
        {
            let response_map = FourierFeatureMap::new(
                1,
                vec![vec![response_frequency]],
                response_map_sha.to_string(),
            )?;
            let covariate_map = FourierFeatureMap::new(
                covariate_dimension,
                vec![frequency.clone()],
                map_digest.clone(),
            )?;
            configurations.push(KernelExpertConfig {
                expert_id: format!("{response_id}-context-{projection}"),
                response_map,
                covariate_map,
                target: target.clone(),
                prior_weight: Rational::new(1, 16)?,
                target_sha256: HASH_C.to_string(),
                response_reference_sha256: response_reference_sha.to_string(),
                covariate_reference_sha256: source_digest.clone(),
            });
        }
    }
    Ok(configurations)
}

fn alpha_and_plan(
    fleet: &FleetBudgetPlan,
    manifest: &KernelFamilyManifest,
    stream_id: String,
) -> Result<(TypedRiskPlan, Rational), Box<dyn Error>> {
    let scope = FleetScope {
        stream_id,
        asset_id: "synthetic-asset".into(),
        evidence_channel_id: "conditional-paired-response".into(),
        asset_index: 1,
        evidence_channel_index: 1,
        deployment_index: 1,
    };
    let local = fleet.local_alpha_for(&scope)?;
    let alpha_test = local.divided_by_integer(2)?;
    let plan = TypedRiskPlan::new(fleet, scope, alpha_test, manifest)?;
    Ok((plan, alpha_test))
}

fn coordinates_per_c058_pair(configurations: &[KernelExpertConfig]) -> u64 {
    configurations
        .iter()
        .map(|config| {
            let response = config.response_map.feature_dimension() as u64;
            let covariate = config.covariate_map.feature_dimension() as u64;
            2 * response + covariate + response * covariate
        })
        .sum()
}

fn feature_map_input_coordinates_per_c058_pair(configurations: &[KernelExpertConfig]) -> u64 {
    configurations
        .iter()
        .map(|config| {
            let response_dot_work = 2_u64
                * config.response_map.input_dimension() as u64
                * config.response_map.frequencies().len() as u64;
            let covariate_dot_work = config.covariate_map.input_dimension() as u64
                * config.covariate_map.frequencies().len() as u64;
            response_dot_work.saturating_add(covariate_dot_work)
        })
        .sum()
}

fn parse_argument(args: &[String], name: &str, default: u64) -> Result<u64, Box<dyn Error>> {
    match args.iter().position(|value| value == name) {
        Some(index) => {
            let value = args.get(index + 1).ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "missing argument value")
            })?;
            Ok(value.parse()?)
        }
        None => Ok(default),
    }
}

fn nearest_rank(values: &mut [u64], quantile: f64) -> u64 {
    if values.is_empty() {
        return 0;
    }
    values.sort_unstable();
    let rank = ((quantile * values.len() as f64).ceil() as usize)
        .max(1)
        .min(values.len());
    values[rank - 1]
}

fn percentile(values: &[f64], quantile: f64) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let index = ((quantile * values.len() as f64).ceil() as usize)
        .max(1)
        .min(values.len())
        - 1;
    values[index]
}

fn paired_bootstrap_mean_ci(
    values: &[f64],
    scenario_id: &str,
    metric: &str,
) -> Result<(f64, f64, f64), Box<dyn Error>> {
    if values.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "cannot bootstrap an empty paired sample",
        )
        .into());
    }
    let seed = paired_stream_seed(
        "cmaq-059-paired-bootstrap-v1",
        &format!("{scenario_id}-{metric}"),
        values.len() as u64,
    )?;
    let mut rng = ChaCha20Rng::from_seed(seed);
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let mut bootstrap = Vec::with_capacity(2_000);
    for _ in 0..2_000 {
        let sample_mean = (0..values.len())
            .map(|_| values[rng.random_range(0..values.len())])
            .sum::<f64>()
            / values.len() as f64;
        bootstrap.push(sample_mean);
    }
    bootstrap.sort_by(f64::total_cmp);
    Ok((
        mean,
        percentile(&bootstrap, 0.025),
        percentile(&bootstrap, 0.975),
    ))
}

fn restricted_delay(first_alarm: Option<u64>, change_point: u64, horizon: u64) -> u64 {
    match first_alarm {
        Some(sequence) if sequence > change_point => sequence - change_point,
        _ => horizon.saturating_add(1),
    }
}

fn is_detection(first_alarm: Option<u64>, change_point: u64) -> bool {
    first_alarm.is_some_and(|sequence| sequence > change_point)
}

fn calibration_sigma(covariate_dimension: usize) -> Result<(f64, String), Box<dyn Error>> {
    // Separate calibration stream at the same declared covariate dimension;
    // it is never reused as a scored test stream.
    let mut config = ScenarioConfig::standard(ScenarioKind::EqualConditionalIid, 50);
    config.covariate_dimension = covariate_dimension;
    let scenario_id = format!("equal-conditional-iid-d{covariate_dimension}");
    let stream = generate_stream_named(
        "cmaq-059-scpt-bandwidth-calibration-v1",
        &config,
        &scenario_id,
        0,
    )?;
    let sigma = median_heuristic_sigma(&stream.observations)?;
    Ok((sigma, stream.stream_sha256))
}

fn scenario_config(kind: ScenarioKind, horizon: u64, covariate_dimension: usize) -> ScenarioConfig {
    let mut config = ScenarioConfig::standard(kind, horizon);
    config.covariate_dimension = covariate_dimension;
    config.amplitude = 0.5;
    if matches!(
        kind,
        ScenarioKind::EqualMarginalConditionalPairingShift
            | ScenarioKind::SparseConditionalShift
            | ScenarioKind::HighFrequencyConditionalShift
    ) {
        config.change_point = 0;
    }
    config
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = std::env::args().collect::<Vec<_>>();
    let replicates = parse_argument(&args, "--replicates", 16)?;
    let horizon = parse_argument(&args, "--horizon", 128)?;
    let covariate_dimension_arg = parse_argument(&args, "--covariate-dimension", 1)?;
    if replicates == 0
        || replicates > 10_000
        || horizon == 0
        || horizon > 1_024
        || covariate_dimension_arg == 0
        || covariate_dimension_arg > 256
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "replicates must be 1..=10000, horizon 1..=1024, covariate dimension 1..=256",
        )
        .into());
    }
    let covariate_dimension = covariate_dimension_arg as usize;
    // Keep the canonical experiment ID; dimension is part of scenario_id.
    // This preserves exact C063/C059 V1 seed parity.
    let experiment_id = EXPERIMENT_ID.to_string();
    let configurations = configs(covariate_dimension)?;
    let manifest = KernelFamilyManifest::build(&configurations, NullCalibration::direct_v1())?;
    let fleet = FleetBudgetPlan::new(Rational::probability(1, 20)?, HASH_A.into(), HASH_B.into())?;
    let (_, alpha_test) = alpha_and_plan(&fleet, &manifest, "matched-calibration-scope".into())?;
    let alpha = alpha_test.numerator() as f64 / alpha_test.denominator() as f64;
    let (sigma, calibration_stream_sha256) = calibration_sigma(covariate_dimension)?;

    let raw_file = File::create(format!(
        "cmaq-059-matched-mc-raw-d{covariate_dimension}.csv"
    ))?;
    let summary_file = File::create(format!(
        "cmaq-059-matched-mc-summary-d{covariate_dimension}.csv"
    ))?;
    let paired_file = File::create(format!(
        "cmaq-059-matched-mc-paired-differences-d{covariate_dimension}.csv"
    ))?;
    let mut raw = BufWriter::new(raw_file);
    let mut summary = BufWriter::new(summary_file);
    let mut paired = BufWriter::new(paired_file);

    writeln!(
        raw,
        "experiment,scenario,covariate_dimension,replicate,arm,horizon,change_point,first_alarm,is_false_alarm,is_detection,restricted_delay,feature_coordinates,feature_map_input_coordinates,kernel_evaluations,knn_distance_coordinates,knn_sort_comparisons,update_latency_p99_ns,seed_sha256,stream_sha256"
    )?;
    writeln!(
        summary,
        "experiment,scenario,covariate_dimension,arm,horizon,replicates,alpha,false_alarms,false_alarm_rate,false_alarm_lower,false_alarm_upper,detections,early_alarms,unconditional_power,power_lower,power_upper,restricted_mean_delay,delay_p50,delay_p90,delay_p95,feature_coordinates_total,feature_map_input_coordinates_total,kernel_evaluations_total,knn_distance_coordinates_total,knn_sort_comparisons_total,update_latency_p50_ns,update_latency_p99_ns,bandwidth,bandwidth_calibration_stream_sha256"
    )?;
    writeln!(
        paired,
        "experiment,scenario,covariate_dimension,metric,contrast,replicates,mean_difference,bootstrap_lower_95,bootstrap_upper_95,bootstrap_replicates"
    )?;

    let scenarios = ScenarioKind::ALL;
    let mut null_family_cells = Vec::new();
    for kind in scenarios {
        let scenario_id = format!("{}-d{covariate_dimension}", kind.id());
        let config = scenario_config(kind, horizon, covariate_dimension);
        let change_point = config.change_point;
        let mut c058_outcomes = Vec::with_capacity(replicates as usize);
        let mut scpt_outcomes = Vec::with_capacity(replicates as usize);
        let mut detections_c058 = Vec::with_capacity(replicates as usize);
        let mut detections_scpt = Vec::with_capacity(replicates as usize);
        let mut false_alarms_c058 = 0_u64;
        let mut false_alarms_scpt = 0_u64;

        for replicate in 0..replicates {
            let stream = generate_stream_named(&experiment_id, &config, &scenario_id, replicate)?;
            let stream_id = format!("{scenario_id}-replicate-{replicate}");
            let (risk_plan, _) = alpha_and_plan(&fleet, &manifest, stream_id)?;
            let mut c058 = CapitalRestartRenewalMonitor::new(
                &risk_plan,
                &manifest,
                &configurations,
                0.5,
                horizon,
            )?;
            let mut scpt = ScptReferenceMonitor::paper_default(sigma, 1e-6, alpha)?;

            let mut c058_alarm = None;
            let mut scpt_alarm = None;
            let mut c058_coordinates = 0_u64;
            let mut c058_map_input_coordinates = 0_u64;
            let mut scpt_kernel_evaluations = 0_u64;
            let mut scpt_knn_distance_coordinates = 0_u64;
            let mut scpt_knn_sort_comparisons = 0_u64;
            let mut c058_latencies = Vec::new();
            let mut scpt_latencies = Vec::new();

            for observation in &stream.observations {
                let pair_id = format!("{}-{}", scenario_id, observation.sequence);

                if c058_alarm.is_none() {
                    let start = Instant::now();
                    let update = c058.observe_pair(
                        observation.sequence,
                        &pair_id,
                        &observation.covariate,
                        &observation.x,
                        &observation.y,
                    )?;
                    c058_latencies.push(start.elapsed().as_nanos().min(u64::MAX as u128) as u64);
                    c058_coordinates =
                        c058_coordinates.saturating_add(coordinates_per_c058_pair(&configurations));
                    c058_map_input_coordinates = c058_map_input_coordinates.saturating_add(
                        feature_map_input_coordinates_per_c058_pair(&configurations),
                    );
                    if update.quarantined {
                        c058_alarm = Some(observation.sequence);
                    }
                }

                if scpt_alarm.is_none() {
                    let start = Instant::now();
                    let update = scpt.observe_pair(
                        observation.sequence,
                        &pair_id,
                        &observation.covariate,
                        &observation.x,
                        &observation.y,
                    )?;
                    scpt_latencies.push(start.elapsed().as_nanos().min(u64::MAX as u128) as u64);
                    for configuration in &update.configurations {
                        let k = configuration.neighbor_count as u64;
                        scpt_kernel_evaluations = scpt_kernel_evaluations.saturating_add(
                            4_u64.saturating_mul(k.saturating_add(k.saturating_mul(k))),
                        );
                        scpt_knn_distance_coordinates = scpt_knn_distance_coordinates
                            .saturating_add(configuration.distance_coordinates_evaluated as u64);
                        scpt_knn_sort_comparisons = scpt_knn_sort_comparisons
                            .saturating_add(configuration.sort_comparisons as u64);
                    }
                    if update.quarantined {
                        scpt_alarm = Some(observation.sequence);
                    }
                }
            }

            let c058_p99 = nearest_rank(&mut c058_latencies, 0.99);
            let scpt_p99 = nearest_rank(&mut scpt_latencies, 0.99);
            let c058_outcome = ArmOutcome {
                first_alarm: c058_alarm,
                feature_coordinates: c058_coordinates,
                kernel_evaluations: 0,
                knn_distance_coordinates: 0,
                knn_sort_comparisons: 0,
                feature_map_input_coordinates: c058_map_input_coordinates,
                update_latencies_ns: c058_latencies,
                update_latency_p99_ns: c058_p99,
            };
            let scpt_outcome = ArmOutcome {
                first_alarm: scpt_alarm,
                feature_coordinates: 0,
                kernel_evaluations: scpt_kernel_evaluations,
                knn_distance_coordinates: scpt_knn_distance_coordinates,
                knn_sort_comparisons: scpt_knn_sort_comparisons,
                feature_map_input_coordinates: 0,
                update_latencies_ns: scpt_latencies,
                update_latency_p99_ns: scpt_p99,
            };

            if kind.is_null() {
                if c058_alarm.is_some() {
                    false_alarms_c058 += 1;
                }
                if scpt_alarm.is_some() {
                    false_alarms_scpt += 1;
                }
            } else {
                detections_c058.push(DetectionTrial {
                    horizon,
                    change_point,
                    first_alarm: c058_alarm,
                });
                detections_scpt.push(DetectionTrial {
                    horizon,
                    change_point,
                    first_alarm: scpt_alarm,
                });
            }

            for (arm, outcome) in [
                (Arm::Cmaq058, &c058_outcome),
                (Arm::ScptFixedBandwidth, &scpt_outcome),
            ] {
                let is_detection = !kind.is_null()
                    && outcome
                        .first_alarm
                        .is_some_and(|alarm| alarm > change_point);
                let restricted_delay = if kind.is_null() {
                    String::new()
                } else if is_detection {
                    (outcome.first_alarm.unwrap() - change_point).to_string()
                } else {
                    horizon.saturating_add(1).to_string()
                };
                let first_alarm = outcome.first_alarm.map_or(String::new(), |x| x.to_string());
                let is_false_alarm = kind.is_null() && outcome.first_alarm.is_some();
                let latency_p99 = outcome.update_latency_p99_ns;
                writeln!(
                    raw,
                    "{experiment_id},{},{covariate_dimension},{replicate},{},{horizon},{change_point},{},{},{},{},{},{},{},{},{},{},{},{}",
                    scenario_id,
                    arm.name(),
                    first_alarm,
                    is_false_alarm,
                    is_detection,
                    restricted_delay,
                    outcome.feature_coordinates,
                    outcome.feature_map_input_coordinates,
                    outcome.kernel_evaluations,
                    outcome.knn_distance_coordinates,
                    outcome.knn_sort_comparisons,
                    latency_p99,
                    stream.seed_sha256,
                    stream.stream_sha256,
                )?;
            }

            c058_outcomes.push(c058_outcome);
            scpt_outcomes.push(scpt_outcome);
        }

        if kind.is_null() {
            let differences = c058_outcomes
                .iter()
                .zip(&scpt_outcomes)
                .map(|(c058, scpt)| {
                    (if c058.first_alarm.is_some() { 1.0 } else { 0.0 })
                        - (if scpt.first_alarm.is_some() { 1.0 } else { 0.0 })
                })
                .collect::<Vec<_>>();
            let (mean, lower, upper) =
                paired_bootstrap_mean_ci(&differences, &scenario_id, "false-alarm-delta")?;
            writeln!(
                paired,
                "{experiment_id},{scenario_id},{covariate_dimension},paired_false_alarm_rate_delta,C058-minus-SCPT,{replicates},{mean:.12},{lower:.12},{upper:.12},2000",
            )?;
        } else {
            let detection_differences = c058_outcomes
                .iter()
                .zip(&scpt_outcomes)
                .map(|(c058, scpt)| {
                    (if is_detection(c058.first_alarm, change_point) {
                        1.0
                    } else {
                        0.0
                    }) - (if is_detection(scpt.first_alarm, change_point) {
                        1.0
                    } else {
                        0.0
                    })
                })
                .collect::<Vec<_>>();
            let delay_differences = c058_outcomes
                .iter()
                .zip(&scpt_outcomes)
                .map(|(c058, scpt)| {
                    restricted_delay(c058.first_alarm, change_point, horizon) as f64
                        - restricted_delay(scpt.first_alarm, change_point, horizon) as f64
                })
                .collect::<Vec<_>>();
            let (power_mean, power_lower, power_upper) =
                paired_bootstrap_mean_ci(&detection_differences, &scenario_id, "power-delta")?;
            let (delay_mean, delay_lower, delay_upper) =
                paired_bootstrap_mean_ci(&delay_differences, &scenario_id, "delay-delta")?;
            writeln!(
                paired,
                "{experiment_id},{scenario_id},{covariate_dimension},unconditional_power_delta,C058-minus-SCPT,{replicates},{power_mean:.12},{power_lower:.12},{power_upper:.12},2000",
            )?;
            writeln!(
                paired,
                "{experiment_id},{scenario_id},{covariate_dimension},restricted_delay_delta,C058-minus-SCPT,{replicates},{delay_mean:.12},{delay_lower:.12},{delay_upper:.12},2000",
            )?;
        }

        for (arm, outcomes) in [
            (Arm::Cmaq058, &c058_outcomes),
            (Arm::ScptFixedBandwidth, &scpt_outcomes),
        ] {
            let feature_coordinates_total =
                outcomes.iter().map(|x| x.feature_coordinates).sum::<u64>();
            let kernel_evaluations_total =
                outcomes.iter().map(|x| x.kernel_evaluations).sum::<u64>();
            let feature_map_input_coordinates_total = outcomes
                .iter()
                .map(|x| x.feature_map_input_coordinates)
                .sum::<u64>();
            let knn_distance_coordinates_total = outcomes
                .iter()
                .map(|x| x.knn_distance_coordinates)
                .sum::<u64>();
            let knn_sort_comparisons_total =
                outcomes.iter().map(|x| x.knn_sort_comparisons).sum::<u64>();
            let mut latencies = outcomes
                .iter()
                .flat_map(|x| x.update_latencies_ns.iter().copied())
                .collect::<Vec<_>>();
            let mut latency_copy = latencies.clone();
            let latency_p50 = nearest_rank(&mut latency_copy, 0.50);
            let latency_p99 = nearest_rank(&mut latencies, 0.99);

            if kind.is_null() {
                let false_alarms = match arm {
                    Arm::Cmaq058 => false_alarms_c058,
                    Arm::ScptFixedBandwidth => false_alarms_scpt,
                };
                let interval = clopper_pearson(false_alarms, replicates, 0.95)?;
                null_family_cells.push(NullCalibrationCell {
                    cell_id: format!("{scenario_id}-H{horizon}-alpha-{}", alpha_test.numerator()),
                    arm_id: arm.name().to_string(),
                    nominal_alpha: alpha,
                    false_alarms,
                    trials: replicates,
                });
                let fields = vec![
                    experiment_id.clone(),
                    scenario_id.clone(),
                    covariate_dimension.to_string(),
                    arm.name().to_string(),
                    horizon.to_string(),
                    replicates.to_string(),
                    format!("{alpha:.12}"),
                    false_alarms.to_string(),
                    format!("{:.12}", interval.estimate),
                    format!("{:.12}", interval.lower),
                    format!("{:.12}", interval.upper),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    feature_coordinates_total.to_string(),
                    feature_map_input_coordinates_total.to_string(),
                    kernel_evaluations_total.to_string(),
                    knn_distance_coordinates_total.to_string(),
                    knn_sort_comparisons_total.to_string(),
                    latency_p50.to_string(),
                    latency_p99.to_string(),
                    format!("{sigma:.12}"),
                    calibration_stream_sha256.clone(),
                ];
                writeln!(summary, "{}", fields.join(","))?;
            } else {
                let trials = match arm {
                    Arm::Cmaq058 => &detections_c058,
                    Arm::ScptFixedBandwidth => &detections_scpt,
                };
                let detection = summarize_detection_trials(trials, 0.95)?;
                let fields = vec![
                    experiment_id.clone(),
                    scenario_id.clone(),
                    covariate_dimension.to_string(),
                    arm.name().to_string(),
                    horizon.to_string(),
                    replicates.to_string(),
                    format!("{alpha:.12}"),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    detection.detections.to_string(),
                    detection.early_alarms.to_string(),
                    format!("{:.12}", detection.unconditional_power),
                    format!("{:.12}", detection.power_interval.lower),
                    format!("{:.12}", detection.power_interval.upper),
                    format!("{:.4}", detection.restricted_mean_delay),
                    detection.restricted_delay_p50.to_string(),
                    detection.restricted_delay_p90.to_string(),
                    detection.restricted_delay_p95.to_string(),
                    feature_coordinates_total.to_string(),
                    feature_map_input_coordinates_total.to_string(),
                    kernel_evaluations_total.to_string(),
                    knn_distance_coordinates_total.to_string(),
                    knn_sort_comparisons_total.to_string(),
                    latency_p50.to_string(),
                    latency_p99.to_string(),
                    format!("{sigma:.12}"),
                    calibration_stream_sha256.clone(),
                ];
                writeln!(summary, "{}", fields.join(","))?;
            }
        }
    }

    let family_report = summarize_null_family(&null_family_cells, 0.95, 0.01)?;
    let family_file = File::create(format!(
        "cmaq-059-matched-mc-null-family-d{covariate_dimension}.csv"
    ))?;
    let mut family_writer = BufWriter::new(family_file);
    writeln!(
        family_writer,
        "cell_id,arm,alpha,false_alarms,trials,observed_rate,pointwise_lower,pointwise_upper,simultaneous_upper,within_tolerance,family_size"
    )?;
    for cell in &family_report.cells {
        writeln!(
            family_writer,
            "{},{},{:.12},{},{},{:.12},{:.12},{:.12},{:.12},{},{}",
            cell.cell_id,
            cell.arm_id,
            cell.nominal_alpha,
            cell.pointwise_interval.successes,
            cell.pointwise_interval.trials,
            cell.observed_rate,
            cell.pointwise_interval.lower,
            cell.pointwise_interval.upper,
            cell.simultaneous_upper,
            cell.within_tolerance,
            family_report.family_size,
        )?;
    }
    raw.flush()?;
    summary.flush()?;
    paired.flush()?;
    family_writer.flush()?;
    eprintln!(
        "completed experiment={} dimension={} replicates={} horizon={} alpha={} sigma={} calibration_stream={}",
        experiment_id,
        covariate_dimension,
        replicates,
        horizon,
        alpha,
        sigma,
        calibration_stream_sha256
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn high_dimensional_expert_inventory_is_valid_and_dimension_bound() {
        for dimension in [1usize, 10, 50, 100, 256] {
            let experts = configs(dimension).unwrap();
            assert_eq!(experts.len(), 16);
            assert!(experts.iter().all(|expert| {
                expert.response_map.input_dimension() == 1
                    && expert.covariate_map.input_dimension() == dimension
                    && expert.covariate_map.frequencies().len() == 1
            }));
            assert!(KernelFamilyManifest::build(&experts, NullCalibration::direct_v1()).is_ok());
        }
    }

    #[test]
    fn map_input_work_scales_with_covariate_dimension() {
        let low = configs(10).unwrap();
        let high = configs(100).unwrap();
        let low_work = feature_map_input_coordinates_per_c058_pair(&low);
        let high_work = feature_map_input_coordinates_per_c058_pair(&high);
        assert!(high_work > low_work);
        assert_eq!(low_work, 16 * (2 + 10));
        assert_eq!(high_work, 16 * (2 + 100));
    }
}
