use melothaea_query_metamorphic::{MetamorphicEvaluationInputV1, evaluate};
use std::error::Error;
use std::fs;
use std::io;

fn main() -> Result<(), Box<dyn Error>> {
    let mut arguments = std::env::args_os();
    let program = arguments.next().unwrap_or_default();
    let Some(input_path) = arguments.next() else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("usage: {} <input.json>", program.to_string_lossy()),
        )
        .into());
    };
    if arguments.next().is_some() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected exactly one input path",
        )
        .into());
    }

    let input_path = std::path::PathBuf::from(input_path);
    let source = fs::read_to_string(input_path)?;
    let input: MetamorphicEvaluationInputV1 = serde_json::from_str(&source)?;
    let report =
        evaluate(&input).map_err(|message| io::Error::new(io::ErrorKind::InvalidData, message))?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
