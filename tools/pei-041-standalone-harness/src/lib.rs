//! Standalone compatibility harness for the PEI-041 numerical verification module.
//!
//! This imports the production verification.rs file and supplies minimal
//! compatibility fixtures for bridge types. It does not replace a full
//! symthaea-sim-bridge crate build.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionMode {
    Unknown,
    DryRun,
    ExternalSolver,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimulationEvidence {
    pub mode: ExecutionMode,
    pub backend: Option<String>,
    pub solver_version: Option<String>,
    pub input_digest: Option<String>,
    pub output_digest: Option<String>,
    pub parser_version: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SimulationMetric {
    pub name: String,
    pub value: f64,
    pub unit: String,
    pub uncertainty: Option<()>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SimulationResult {
    pub request_id: String,
    pub converged: bool,
    pub confidence: f64,
    pub metrics: Vec<SimulationMetric>,
    pub evidence: SimulationEvidence,
}

impl SimulationResult {
    pub fn converged(request_id: impl Into<String>, confidence: f64) -> Self {
        Self {
            request_id: request_id.into(),
            converged: true,
            confidence,
            metrics: Vec::new(),
            evidence: SimulationEvidence {
                mode: ExecutionMode::Unknown,
                backend: None,
                solver_version: None,
                input_digest: None,
                output_digest: None,
                parser_version: None,
            },
        }
    }

    pub fn dry_run(
        request_id: impl Into<String>,
        backend: impl Into<String>,
        confidence: f64,
    ) -> Self {
        let mut result = Self::converged(request_id, confidence);
        result.evidence.mode = ExecutionMode::DryRun;
        result.evidence.backend = Some(backend.into());
        result
    }

    pub fn with_metric(
        mut self,
        name: impl Into<String>,
        value: f64,
        unit: impl Into<String>,
    ) -> Self {
        self.metrics.push(SimulationMetric {
            name: name.into(),
            value,
            unit: unit.into(),
            uncertainty: None,
        });
        self
    }

    // Mirrors the bridge admission conditions used by PEI-041. Full
    // production integration is still checked by the package-level job.
    pub fn is_engineering_evidence(&self) -> bool {
        self.converged
            && self.confidence.is_finite()
            && (0.0..=1.0).contains(&self.confidence)
            && !self.metrics.is_empty()
            && self.evidence.mode == ExecutionMode::ExternalSolver
            && self
                .evidence
                .backend
                .as_deref()
                .is_some_and(|v| !v.trim().is_empty())
            && self
                .evidence
                .solver_version
                .as_deref()
                .is_some_and(|v| !v.trim().is_empty())
            && self
                .evidence
                .input_digest
                .as_deref()
                .is_some_and(|v| !v.trim().is_empty())
            && self
                .evidence
                .output_digest
                .as_deref()
                .is_some_and(|v| !v.trim().is_empty())
            && self
                .evidence
                .parser_version
                .as_deref()
                .is_some_and(|v| !v.trim().is_empty())
    }
}

#[path = "../../../crates/bridges/symthaea-sim-bridge/src/verification.rs"]
pub mod verification;
