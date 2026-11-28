// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root

//! Emit the evaluator-safe model projection for a previously schema-validated
//! CGRB scenario manifest. This CLI does not validate the complete Draft 2020-12
//! schema and never prints evaluator-only gold labels.

use serde::Serialize;
use std::env;
use std::error::Error;
use std::fs;
use std::io::{self, Write};
use symthaea_soma::cgrb_scenario::CgrbScenarioEnvelopeV1;

#[derive(Serialize)]
struct ProjectionOutput<'a> {
    manifest_digest: &'a str,
    model_view: &'a symthaea_soma::cgrb_scenario::CgrbModelVisibleScenarioV1,
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let input_path = args.next().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "usage: cgrb_project_scenario <schema-validated-scenario.json>",
        )
    })?;
    if args.next().is_some() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected exactly one scenario manifest path",
        )
        .into());
    }

    let raw_manifest = fs::read_to_string(&input_path)?;
    let envelope = CgrbScenarioEnvelopeV1::from_validated_json(&raw_manifest)?;
    let output = ProjectionOutput {
        manifest_digest: envelope.manifest_digest(),
        model_view: envelope.model_view(),
    };

    let stdout = io::stdout();
    let mut lock = stdout.lock();
    serde_json::to_writer_pretty(&mut lock, &output)?;
    writeln!(&mut lock)?;
    lock.flush()?;
    Ok(())
}
