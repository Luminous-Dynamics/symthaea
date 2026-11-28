#![forbid(unsafe_code)]

use std::error::Error;

use cmaq_066_copula_dependence_benchmark::{
    generate_stream_named, marginal_diagnostics, ScenarioConfig, ScenarioKind,
};

fn main() -> Result<(), Box<dyn Error>> {
    println!(
        "scenario,p,d,horizon,seed_sha256,stream_sha256,max_mean_gap,max_variance_gap,cov_x_01,cov_y_01"
    );
    for kind in [
        ScenarioKind::EqualConditionalJointNull,
        ScenarioKind::GaussianCopulaShift,
        ScenarioKind::SparseBlockCopulaShift,
        ScenarioKind::ContextualGaussianCopulaShift,
    ] {
        let mut config = ScenarioConfig::standard(kind, 4_096);
        config.change_point = 1_024;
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
        println!(
            "{},{},{},{},{},{},{:.8},{:.8},{:.8},{:.8}",
            kind.id(),
            config.response_dimension,
            config.covariate_dimension,
            config.horizon,
            stream.seed_sha256,
            stream.stream_sha256,
            diagnostics.max_abs_marginal_mean_gap,
            diagnostics.max_abs_marginal_variance_gap,
            diagnostics.covariance_x[0][1],
            diagnostics.covariance_y[0][1],
        );
    }
    Ok(())
}
