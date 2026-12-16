use symthaea_factor_graph::exact::{
    DynamicPotentialSlot, ExactEliminationOrder, ExactFactorGraph, ExactInferenceContext,
    ExactQueryPlan,
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Latent macro regime Z (0 = normal, 1 = stressed), employment access E,
    // and supplier resilience S. E and S are conditionally independent given
    // Z, but become correlated when Z is marginalized out.
    let mut graph = ExactFactorGraph::new(vec![2, 2, 2])?;
    graph.add_potential(vec![0], vec![0.7, 0.3], "macro-regime-prior")?;
    graph.add_potential(
        vec![0, 1],
        vec![0.90, 0.10, 0.35, 0.65],
        "employment-given-regime",
    )?;
    graph.add_potential(
        vec![0, 2],
        vec![0.85, 0.15, 0.25, 0.75],
        "supplier-given-regime",
    )?;

    let mut plan = ExactQueryPlan::compile(
        &graph,
        &[1, 2],
        vec![DynamicPotentialSlot {
            name: "macro-scenario".into(),
            scope: vec![0],
        }],
        vec![],
        ExactEliminationOrder::MinFill,
        32,
    )?;

    let scenarios = [
        ("baseline", vec![1.0, 1.0]),
        ("stress-evidence", vec![1.0, 2.5]),
    ];

    for (name, weights) in scenarios {
        let mut context = ExactInferenceContext::default();
        context.potentials.insert("macro-scenario".into(), weights);
        let result = plan.evaluate(&context)?;
        println!("{name}: {:?}", result.conditional_probabilities);
        println!(
            "  hard-feasible assignments={}, weighted bucket recomputations={}/{}",
            result.hard_feasible_assignments,
            result.weighted_buckets_recomputed,
            result.total_buckets
        );
    }

    Ok(())
}
