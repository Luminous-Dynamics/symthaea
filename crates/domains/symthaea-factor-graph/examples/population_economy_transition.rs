use symthaea_factor_graph::exact::{
    DynamicPotentialSlot, ExactEliminationOrder, ExactFactorGraph, ExactInferenceContext,
    ExactQueryPlan,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // One-step synthetic population/economy transition:
    // E = employment access, S = supplier resilience, C = credit access,
    // Z = shared latent macro regime. The three subsystems evolve
    // conditionally on their own previous state and Z.
    let mut graph = ExactFactorGraph::new(vec![2; 7])?;
    graph.add_potential(vec![0], vec![0.3, 0.7], "initial-employment")?;
    graph.add_potential(vec![1], vec![0.25, 0.75], "initial-supplier")?;
    graph.add_potential(vec![2], vec![0.45, 0.55], "initial-credit")?;
    graph.add_potential(vec![3], vec![0.8, 0.2], "macro-regime-prior")?;

    // Tables use scope order (previous state, macro regime, next state).
    graph.add_potential(
        vec![0, 3, 4],
        vec![0.8, 0.2, 0.95, 0.05, 0.1, 0.9, 0.4, 0.6],
        "employment-transition",
    )?;
    graph.add_potential(
        vec![1, 3, 5],
        vec![0.75, 0.25, 0.9, 0.1, 0.1, 0.9, 0.35, 0.65],
        "supplier-transition",
    )?;
    graph.add_potential(
        vec![2, 3, 6],
        vec![0.7, 0.3, 0.85, 0.15, 0.15, 0.85, 0.45, 0.55],
        "credit-transition",
    )?;

    // Query only the next-period population/economic state. Previous states
    // and the latent regime are marginalized out by the compiled plan.
    let mut plan = ExactQueryPlan::compile(
        &graph,
        &[4, 5, 6],
        vec![DynamicPotentialSlot {
            name: "macro-scenario".into(),
            scope: vec![3],
        }],
        vec![],
        ExactEliminationOrder::MinFill,
        128,
    )?;

    let scenarios = [
        ("baseline", vec![1.0, 1.0]),
        ("recession-evidence", vec![1.0, 2.0]),
    ];
    for (label, macro_weights) in scenarios {
        let mut context = ExactInferenceContext::default();
        context
            .potentials
            .insert("macro-scenario".into(), macro_weights);
        let result = plan.evaluate(&context)?;
        println!("{label}: next state order is [employment, supplier resilience, credit]");
        for (index, probability) in result.conditional_probabilities.iter().enumerate() {
            println!("  {index:03b}: {probability:.8}");
        }
        println!(
            "  hard feasible next-state assignments: {} / 8; weighted buckets recomputed: {}/{}",
            result.hard_feasible_assignments,
            result.weighted_buckets_recomputed,
            result.total_buckets,
        );
    }
    Ok(())
}
