use rtl_math::{
    artifact_export::{export_kernel_json_with_provenance, KernelArtifactProvenance},
    MarkovKernel,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let kernel = MarkovKernel::new(
        vec!["start", "middle", "goal", "never"],
        vec![
            vec![0.1, 0.2, 0.7, 0.0],
            vec![0.0, 1.0 / 3.0, 2.0 / 3.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0],
            vec![0.0, 0.0, 0.0, 1.0],
        ],
    )?;

    // This SHA-256 is a fixture sentinel for the example. Real integrations
    // must pass the digest of the canonical serialized controller artifact.
    let provenance = KernelArtifactProvenance {
        controller_id: "demo-controller-v1",
        controller_digest: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        controller_semantics: "state_conditioned_memoryless_policy",
        state_schema: "DemoWorldState.v1",
        clock_id: "demo-clock-v1",
        clock_unit: "tick",
        clock_origin: "episode_start_monotonic",
        environment_id: "sim-world-layout-01",
        environment_digest: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        data_epoch: "calibration-epoch-2026-12-18-a",
        calibration_data_digest: "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd",
        target_state_indices: &[2],
    };

    print!("{}", export_kernel_json_with_provenance(&kernel, &[0], &provenance)?);
    Ok(())
}
