use rtl_math::{artifact_export::export_kernel_json, MarkovKernel};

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

    print!("{}", export_kernel_json(&kernel, &[0])?);
    Ok(())
}
