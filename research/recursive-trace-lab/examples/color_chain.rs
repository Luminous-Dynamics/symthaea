use rtl_math::MarkovKernel;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let chain = MarkovKernel::new(
        vec!["red", "green", "blue"],
        vec![
            vec![0.5, 0.25, 0.25],
            vec![0.25, 0.75, 0.0],
            vec![1.0 / 3.0, 2.0 / 3.0, 0.0],
        ],
    )?;

    for (name, window) in [
        ("red-green", vec![0, 1]),
        ("red-blue", vec![0, 2]),
        ("green-blue", vec![1, 2]),
    ] {
        let traced = chain.trace(&window)?;
        println!("{name}: {:?}", traced.kernel.transitions());
        println!("  expected raw return steps: {:?}", traced.expected_return_steps);
        println!("  diagnostics: {:?}", traced.diagnostics);
    }

    Ok(())
}
