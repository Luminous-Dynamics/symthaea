#![forbid(unsafe_code)]

use std::error::Error;

use cmaq_066_copula_dependence_benchmark::{
    generate_stream_named, marginal_diagnostics, ScenarioConfig, ScenarioKind,
};
use cmaq_059_finite_sample_calibration::scpt::ScptReferenceMonitor;

fn main() -> Result<(), Box<dyn Error>> {
    println!(
        "scenario,p,d,horizon,seed_sha256,scenario_config_sha256,stream_sha256,max_mean_gap,max_variance_gap,cov_x_01,cov_y_01,scpt_first_alarm,scpt_log_e"
    );
    for kind in [
        ScenarioKind::EqualConditionalJointNull,
        ScenarioKind::GaussianCopulaShift,
        ScenarioKind::SparseBlockCopulaShift,
        ScenarioKind::ContextualGaussianCopulaShift,
    ] {
        let mut config = ScenarioConfig::standard(kind, 256);
        config.change_point = 64;
        config.response_dimension = 8;
        config.covariate_dimension = 10;
        config.alternative_correlation = 0.65;
        config.support_fraction = 0.5;
        let scenario_id = format!("{}-p8-d10", kind.id());
        let stream = generate_stream_named(
            "cmaq-066-copula-smoke-v1",
            &config,
            &scenario_id,
            1,
        )?;
        let diagnostics = marginal_diagnostics(&stream);

        // The SCPT baseline accepts vector responses. This fixed-bandwidth
        // invocation checks the vector API and stream wiring only; it is not
        // the matched-bandwidth power comparison or a qualification run.
        let sigma = (config.response_dimension as f64).sqrt();
        let mut scpt = ScptReferenceMonitor::paper_default(sigma, 1e-6, 0.05)?;
        let mut scpt_first_alarm = None;
        for observation in &stream.observations {
            let update = scpt.observe_pair(
                observation.sequence,
                &format!("{}-{}", scenario_id, observation.sequence),
                &observation.covariate,
                &observation.x,
                &observation.y,
            )?;
            if update.quarantined {
                scpt_first_alarm = Some(observation.sequence);
                break;
            }
        }
        println!(
            "{},{},{},{},{},{},{},{:.8},{:.8},{:.8},{:.8},{},{:.8}",
            kind.id(),
            config.response_dimension,
            config.covariate_dimension,
            config.horizon,
            stream.seed_sha256,
            stream.scenario_config_sha256,
            stream.stream_sha256,
            diagnostics.max_abs_marginal_mean_gap,
            diagnostics.max_abs_marginal_variance_gap,
            diagnostics.covariance_x[0][1],
            diagnostics.covariance_y[0][1],
            scpt_first_alarm.map_or_else(|| "none".to_string(), |value| value.to_string()),
            scpt.log_e_value(),
        );
    }
    Ok(())
}
