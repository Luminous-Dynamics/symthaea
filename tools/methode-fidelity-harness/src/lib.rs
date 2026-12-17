//! A small, dependency-free conformance auditor for reference-anchored scientific methods.
//!
//! This crate does not execute scientific workloads or decide whether a scientific
//! conclusion is true. It checks whether an execution receipt faithfully matches
//! an independently reviewed method contract, and keeps method fidelity separate
//! from scientific-result validation.

use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FitScope {
    TrainingOnly,
    TrainingAndValidation,
    AllRecords,
    Unknown,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReplayOutcome {
    Passed,
    Failed,
    NotRun,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScientificResult {
    Supported,
    Unsupported,
    Inconclusive,
    NotEvaluated,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Disposition {
    NotExecuted,
    ExecutedWithDeclaredDeviation,
    /// Method fields conform and the supplied replay receipt matches its pinned identity,
    /// but authenticated verifier execution/isolation is not established by this harness.
    MethodConformantPendingAuthenticatedReplay,
    Unresolved,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CheckStatus {
    Pass,
    DeclaredDeviation,
    Mismatch,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckResult {
    pub check_id: String,
    pub status: CheckStatus,
    pub explanation: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProtocolReview {
    /// Set only by an independently maintained protocol-review process.
    pub approved: bool,
    pub reviewer_id: String,
    pub review_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DatasetContract {
    pub dataset_id: String,
    pub version: String,
    pub artifact_sha256: String,
    pub split_manifest_sha256: String,
    pub train_records: u64,
    pub validation_records: u64,
    pub test_records: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreprocessingContract {
    pub pipeline_sha256: String,
    pub fit_scope: FitScope,
    pub fitted_on_split_manifest_sha256: String,
    pub fitted_record_count: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComponentContract {
    pub role: String,
    pub implementation_sha256: String,
    pub configuration_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BaselineContract {
    pub baseline_id: String,
    pub configuration_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetricContract {
    pub metric_id: String,
    pub definition_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BudgetContract {
    pub policy_sha256: String,
    pub required_epochs: u64,
    pub max_training_records: u64,
    pub max_wall_time_ms: u64,
    pub max_peak_memory_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayVerifierContract {
    /// Independently pinned by the reviewed protocol, not supplied by the candidate receipt.
    pub verifier_id: String,
    /// Identifies the expected replay verifier implementation/version.
    pub verifier_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MethodContract {
    pub contract_id: String,
    pub contract_sha256: String,
    pub reference_claim_id: String,
    pub reference_claim_sha256: String,
    pub reference_source_id: String,
    pub reference_artifact_sha256: String,
    pub reference_passage_sha256: String,
    pub review: ProtocolReview,
    pub replay_verifier: ReplayVerifierContract,
    pub dataset: DatasetContract,
    pub preprocessing: PreprocessingContract,
    pub required_components: Vec<ComponentContract>,
    pub required_baselines: Vec<BaselineContract>,
    pub required_metrics: Vec<MetricContract>,
    pub budget: BudgetContract,
    pub required_outputs: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComponentUse {
    pub role: String,
    pub implementation_sha256: String,
    pub configuration_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BaselineUse {
    pub baseline_id: String,
    pub configuration_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetricUse {
    pub metric_id: String,
    pub definition_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputArtifact {
    pub artifact_id: String,
    pub artifact_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayReceipt {
    pub outcome: ReplayOutcome,
    pub verifier_id: String,
    pub verifier_sha256: String,
    pub replayed_contract_sha256: String,
    /// The independently replayed output artifacts must match the execution record.
    pub replayed_outputs: Vec<OutputArtifact>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeclaredDeviation {
    /// Must match a check ID emitted by this auditor, e.g. "dataset.counts".
    pub check_id: String,
    pub rationale: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionReceipt {
    pub execution_id: String,
    pub method_contract_sha256: String,
    pub execution_started: bool,
    pub execution_finished: bool,
    /// Retained for audit only. This field never affects qualification.
    pub producer_asserted_success: bool,

    pub dataset_id: String,
    pub dataset_version: String,
    pub dataset_artifact_sha256: String,
    pub split_manifest_sha256: String,
    pub train_records: u64,
    pub validation_records: u64,
    pub test_records: u64,

    pub preprocessing_pipeline_sha256: String,
    pub preprocessing_fit_scope: FitScope,
    pub preprocessing_fit_split_manifest_sha256: String,
    pub preprocessing_fitted_record_count: u64,

    pub components: Vec<ComponentUse>,
    pub baselines: Vec<BaselineUse>,
    pub metrics: Vec<MetricUse>,

    pub budget_policy_sha256: String,
    pub epochs_executed: u64,
    pub training_records_used: u64,
    pub wall_time_ms: u64,
    pub peak_memory_bytes: u64,

    pub outputs: Vec<OutputArtifact>,
    pub replay: ReplayReceipt,
    /// Producer-declared outcome only. This harness does not adjudicate scientific truth.
    pub scientific_result: ScientificResult,
    pub declared_deviations: Vec<DeclaredDeviation>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClaimPermissions {
    /// Local method contract checks passed; this is not a scientific reproduction claim.
    pub method_contract_conformant: bool,
    /// Always false in this in-memory harness. #13818's authenticated replay service must
    /// grant reproduction status only after verifying the receipt, identity and isolation.
    pub may_claim_reference_protocol_reproduced: bool,
    /// Always false; independent scientific adjudication owns this decision.
    pub may_claim_scientific_result_supported: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuditReport {
    pub disposition: Disposition,
    pub scientific_result: ScientificResult,
    pub permissions: ClaimPermissions,
    pub checks: Vec<CheckResult>,
}

#[derive(Default)]
struct AuditFlags {
    hard_failure: bool,
    undeclared_mismatch: bool,
    declared_mismatch: bool,
    invalid_deviation_declaration: bool,
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
}

/// Output IDs are opaque single-segment identifiers, never filesystem paths.
fn is_safe_artifact_id(value: &str) -> bool {
    !value.is_empty()
        && !value.starts_with('.')
        && value.bytes().all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
}

fn check(
    checks: &mut Vec<CheckResult>,
    flags: &mut AuditFlags,
    check_id: &str,
    passed: bool,
    hard_gate: bool,
    deviations: &BTreeMap<String, String>,
    explanation: &str,
) {
    if passed {
        checks.push(CheckResult {
            check_id: check_id.to_string(),
            status: CheckStatus::Pass,
            explanation: explanation.to_string(),
        });
        return;
    }

    let declared = deviations.get(check_id).is_some_and(|rationale| !rationale.trim().is_empty());
    if declared && !hard_gate {
        flags.declared_mismatch = true;
        checks.push(CheckResult {
            check_id: check_id.to_string(),
            status: CheckStatus::DeclaredDeviation,
            explanation: deviations[check_id].clone(),
        });
    } else {
        if hard_gate {
            flags.hard_failure = true;
        } else {
            flags.undeclared_mismatch = true;
        }
        checks.push(CheckResult {
            check_id: check_id.to_string(),
            status: CheckStatus::Mismatch,
            explanation: explanation.to_string(),
        });
    }
}

fn unique_deviations(receipt: &ExecutionReceipt) -> (BTreeMap<String, String>, bool) {
    let mut declarations = BTreeMap::new();
    let mut duplicate = false;
    for deviation in &receipt.declared_deviations {
        if declarations.insert(deviation.check_id.clone(), deviation.rationale.clone()).is_some() {
            duplicate = true;
        }
    }
    (declarations, duplicate)
}

fn valid_contract(contract: &MethodContract) -> bool {
    !contract.contract_id.trim().is_empty()
        && is_sha256(&contract.contract_sha256)
        && !contract.reference_claim_id.trim().is_empty()
        && is_sha256(&contract.reference_claim_sha256)
        && !contract.reference_source_id.trim().is_empty()
        && is_sha256(&contract.reference_artifact_sha256)
        && is_sha256(&contract.reference_passage_sha256)
        && contract.review.approved
        && !contract.review.reviewer_id.trim().is_empty()
        && is_sha256(&contract.review.review_sha256)
        && !contract.replay_verifier.verifier_id.trim().is_empty()
        && is_sha256(&contract.replay_verifier.verifier_sha256)
        && contract.replay_verifier.verifier_id != contract.review.reviewer_id
        && !contract.dataset.dataset_id.trim().is_empty()
        && !contract.dataset.version.trim().is_empty()
        && is_sha256(&contract.dataset.artifact_sha256)
        && is_sha256(&contract.dataset.split_manifest_sha256)
        && is_sha256(&contract.preprocessing.pipeline_sha256)
        && is_sha256(&contract.preprocessing.fitted_on_split_manifest_sha256)
        && !contract.required_components.is_empty()
        && contract.required_components.iter().all(|c| {
            !c.role.trim().is_empty()
                && is_sha256(&c.implementation_sha256)
                && is_sha256(&c.configuration_sha256)
        })
        && contract.required_baselines.iter().all(|b| !b.baseline_id.trim().is_empty() && is_sha256(&b.configuration_sha256))
        && contract.required_metrics.iter().all(|m| !m.metric_id.trim().is_empty() && is_sha256(&m.definition_sha256))
        && is_sha256(&contract.budget.policy_sha256)
        && !contract.required_outputs.is_empty()
        && contract.required_outputs.iter().all(|id| is_safe_artifact_id(id))
        && {
            let output_ids: BTreeSet<&str> = contract.required_outputs.iter().map(String::as_str).collect();
            output_ids.len() == contract.required_outputs.len()
        }
        && contract.preprocessing.fit_scope != FitScope::Unknown
        && contract.preprocessing.fitted_on_split_manifest_sha256 == contract.dataset.split_manifest_sha256
        && match contract.preprocessing.fit_scope {
            FitScope::TrainingOnly => contract.preprocessing.fitted_record_count == contract.dataset.train_records,
            FitScope::TrainingAndValidation => contract.dataset.train_records
                .checked_add(contract.dataset.validation_records)
                == Some(contract.preprocessing.fitted_record_count),
            FitScope::AllRecords => contract.dataset.train_records
                .checked_add(contract.dataset.validation_records)
                .and_then(|count| count.checked_add(contract.dataset.test_records))
                == Some(contract.preprocessing.fitted_record_count),
            FitScope::Unknown => false,
        }
        && contract.dataset.train_records > 0
        && contract.dataset.test_records > 0
        && contract.budget.required_epochs > 0
        && contract.budget.max_training_records >= contract.dataset.train_records
        && contract.budget.max_wall_time_ms > 0
        && contract.budget.max_peak_memory_bytes > 0
}

fn contains_required_components(contract: &MethodContract, receipt: &ExecutionReceipt) -> bool {
    let required_roles: BTreeSet<&str> = contract.required_components.iter().map(|c| c.role.as_str()).collect();
    let actual_roles: BTreeSet<&str> = receipt.components.iter().map(|c| c.role.as_str()).collect();
    required_roles.len() == contract.required_components.len()
        && actual_roles.len() == receipt.components.len()
        && required_roles == actual_roles
        && contract.required_components.iter().all(|required| {
            receipt.components.iter().any(|actual| {
                actual.role == required.role
                    && actual.implementation_sha256 == required.implementation_sha256
                    && actual.configuration_sha256 == required.configuration_sha256
            })
        })
}

fn contains_required_baselines(contract: &MethodContract, receipt: &ExecutionReceipt) -> bool {
    let required_ids: BTreeSet<&str> = contract.required_baselines.iter().map(|b| b.baseline_id.as_str()).collect();
    let actual_ids: BTreeSet<&str> = receipt.baselines.iter().map(|b| b.baseline_id.as_str()).collect();
    required_ids.len() == contract.required_baselines.len()
        && actual_ids.len() == receipt.baselines.len()
        && required_ids == actual_ids
        && contract.required_baselines.iter().all(|required| {
            receipt.baselines.iter().any(|actual| {
                actual.baseline_id == required.baseline_id
                    && actual.configuration_sha256 == required.configuration_sha256
            })
        })
}

fn contains_required_metrics(contract: &MethodContract, receipt: &ExecutionReceipt) -> bool {
    let required_ids: BTreeSet<&str> = contract.required_metrics.iter().map(|m| m.metric_id.as_str()).collect();
    let actual_ids: BTreeSet<&str> = receipt.metrics.iter().map(|m| m.metric_id.as_str()).collect();
    required_ids.len() == contract.required_metrics.len()
        && actual_ids.len() == receipt.metrics.len()
        && required_ids == actual_ids
        && contract.required_metrics.iter().all(|required| {
            receipt.metrics.iter().any(|actual| {
                actual.metric_id == required.metric_id
                    && actual.definition_sha256 == required.definition_sha256
            })
        })
}

fn contains_required_outputs(contract: &MethodContract, receipt: &ExecutionReceipt) -> bool {
    let expected: BTreeSet<&str> = contract.required_outputs.iter().map(String::as_str).collect();
    let actual: BTreeSet<&str> = receipt.outputs.iter().map(|output| output.artifact_id.as_str()).collect();
    expected.len() == contract.required_outputs.len()
        && actual.len() == receipt.outputs.len()
        && expected == actual
        && receipt.outputs.iter().all(|output| {
            is_safe_artifact_id(&output.artifact_id) && is_sha256(&output.artifact_sha256)
        })
}

/// Audits a receipt against an independently reviewed method contract.
///
/// Declared non-critical deviations are reported as exploratory execution, never
/// as faithful reproduction. Missing artifacts, incomplete execution, resource
/// overruns and failed/unavailable independent replay remain unresolved.
pub fn audit_method(contract: &MethodContract, receipt: &ExecutionReceipt) -> AuditReport {
    let scientific_result = receipt.scientific_result.clone();

    if !receipt.execution_started {
        return AuditReport {
            disposition: Disposition::NotExecuted,
            scientific_result: ScientificResult::NotEvaluated,
            permissions: ClaimPermissions {
                method_contract_conformant: false,
                may_claim_reference_protocol_reproduced: false,
                may_claim_scientific_result_supported: false,
            },
            checks: vec![CheckResult {
                check_id: "execution.started".to_string(),
                status: CheckStatus::Pass,
                explanation: "Execution did not start; no result is admitted.".to_string(),
            }],
        };
    }

    let (deviations, duplicate_declarations) = unique_deviations(receipt);
    let mut checks = Vec::new();
    let mut flags = AuditFlags::default();

    check(
        &mut checks,
        &mut flags,
        "contract.valid",
        valid_contract(contract),
        true,
        &deviations,
        "The reference contract is incomplete, malformed, or lacks independent protocol approval.",
    );
    check(
        &mut checks,
        &mut flags,
        "contract.binding",
        receipt.method_contract_sha256 == contract.contract_sha256 && is_sha256(&receipt.method_contract_sha256),
        true,
        &deviations,
        "Execution receipt is not bound to the exact reviewed method contract.",
    );
    check(
        &mut checks,
        &mut flags,
        "deviations.unique",
        !duplicate_declarations,
        true,
        &deviations,
        "Duplicate deviation declarations make the execution record ambiguous.",
    );

    check(
        &mut checks, &mut flags, "dataset.identity",
        receipt.dataset_id == contract.dataset.dataset_id
            && receipt.dataset_version == contract.dataset.version
            && receipt.dataset_artifact_sha256 == contract.dataset.artifact_sha256
            && is_sha256(&receipt.dataset_artifact_sha256),
        false, &deviations, "Dataset identity, version, or raw artifact digest differs from the reference.",
    );
    check(
        &mut checks, &mut flags, "dataset.split",
        receipt.split_manifest_sha256 == contract.dataset.split_manifest_sha256
            && is_sha256(&receipt.split_manifest_sha256),
        false, &deviations, "Dataset split manifest differs from the reference.",
    );
    check(
        &mut checks, &mut flags, "dataset.counts",
        receipt.train_records == contract.dataset.train_records
            && receipt.validation_records == contract.dataset.validation_records
            && receipt.test_records == contract.dataset.test_records,
        false, &deviations, "Observed dataset partition counts differ from the reference.",
    );
    check(
        &mut checks, &mut flags, "preprocessing.pipeline",
        receipt.preprocessing_pipeline_sha256 == contract.preprocessing.pipeline_sha256
            && is_sha256(&receipt.preprocessing_pipeline_sha256),
        false, &deviations, "Preprocessing graph/configuration digest differs from the reference.",
    );
    check(
        &mut checks, &mut flags, "preprocessing.fit",
        receipt.preprocessing_fit_scope == contract.preprocessing.fit_scope
            && receipt.preprocessing_fit_split_manifest_sha256 == contract.preprocessing.fitted_on_split_manifest_sha256
            && receipt.preprocessing_fitted_record_count == contract.preprocessing.fitted_record_count,
        false, &deviations, "Preprocessing fit scope or fitted-record lineage differs from the reference.",
    );
    check(
        &mut checks, &mut flags, "method.components",
        contains_required_components(contract, receipt),
        false, &deviations, "One or more mandatory method components are missing or substituted.",
    );
    check(
        &mut checks, &mut flags, "method.baselines",
        contains_required_baselines(contract, receipt),
        false, &deviations, "One or more mandatory baselines are missing or changed.",
    );
    check(
        &mut checks, &mut flags, "method.metrics",
        contains_required_metrics(contract, receipt),
        false, &deviations, "One or more required metric definitions are missing or changed.",
    );
    check(
        &mut checks, &mut flags, "budget.policy",
        receipt.budget_policy_sha256 == contract.budget.policy_sha256
            && is_sha256(&receipt.budget_policy_sha256),
        false, &deviations, "Execution used a different resource/budget policy.",
    );
    check(
        &mut checks, &mut flags, "budget.epochs",
        receipt.epochs_executed == contract.budget.required_epochs,
        false, &deviations, "Executed epoch/iteration count differs from the declared method.",
    );
    check(
        &mut checks, &mut flags, "budget.training_records",
        receipt.training_records_used == contract.dataset.train_records,
        false, &deviations, "Training sample count differs from the reference protocol.",
    );
    check(
        &mut checks, &mut flags, "budget.training_records_cap",
        receipt.training_records_used <= contract.budget.max_training_records,
        true, &deviations, "Training sample count exceeded the independently reviewed resource cap.",
    );
    check(
        &mut checks, &mut flags, "budget.resources",
        receipt.wall_time_ms <= contract.budget.max_wall_time_ms
            && receipt.peak_memory_bytes <= contract.budget.max_peak_memory_bytes,
        true, &deviations, "Actual resource use exceeded the independently reviewed budget cap.",
    );
    check(
        &mut checks, &mut flags, "outputs.complete",
        contains_required_outputs(contract, receipt),
        true, &deviations, "The output list differs from the reviewed exact artifact allowlist or contains an invalid identifier/digest.",
    );
    check(
        &mut checks, &mut flags, "execution.complete",
        receipt.execution_finished,
        true, &deviations, "Execution did not complete.",
    );
    check(
        &mut checks, &mut flags, "replay.independent",
        receipt.replay.outcome == ReplayOutcome::Passed
            && receipt.replay.verifier_id == contract.replay_verifier.verifier_id
            && receipt.replay.verifier_sha256 == contract.replay_verifier.verifier_sha256
            && receipt.replay.replayed_contract_sha256 == contract.contract_sha256
            && receipt.replay.replayed_outputs == receipt.outputs,
        true, &deviations, "Independent replay is missing, failed, or not bound to the reviewed method contract.",
    );

    let used_deviation_ids: BTreeSet<String> = checks
        .iter()
        .filter(|result| result.status == CheckStatus::DeclaredDeviation)
        .map(|result| result.check_id.clone())
        .collect();
    let orphan_declaration = deviations.keys().any(|id| !used_deviation_ids.contains(id));
    if orphan_declaration {
        flags.invalid_deviation_declaration = true;
        checks.push(CheckResult {
            check_id: "deviations.no_orphans".to_string(),
            status: CheckStatus::Mismatch,
            explanation: "A declared deviation did not correspond to an observed contract mismatch.".to_string(),
        });
    }

    if receipt.execution_id.trim().is_empty() {
        flags.hard_failure = true;
        checks.push(CheckResult {
            check_id: "execution.identity".to_string(),
            status: CheckStatus::Mismatch,
            explanation: "Execution receipt has no stable execution identifier.".to_string(),
        });
    }
    let output_ids: BTreeSet<&str> = receipt.outputs.iter().map(|output| output.artifact_id.as_str()).collect();
    if output_ids.len() != receipt.outputs.len() {
        flags.hard_failure = true;
        checks.push(CheckResult {
            check_id: "outputs.unique".to_string(),
            status: CheckStatus::Mismatch,
            explanation: "Execution receipt contains duplicate output artifact identifiers.".to_string(),
        });
    }
    if receipt.outputs.iter().any(|output| !is_safe_artifact_id(&output.artifact_id)) {
        flags.hard_failure = true;
        checks.push(CheckResult {
            check_id: "outputs.identifiers".to_string(),
            status: CheckStatus::Mismatch,
            explanation: "Output artifact identifiers must be single-segment opaque IDs, not filesystem paths.".to_string(),
        });
    }

    let disposition = if flags.hard_failure
        || flags.undeclared_mismatch
        || flags.invalid_deviation_declaration
    {
        Disposition::Unresolved
    } else if flags.declared_mismatch {
        Disposition::ExecutedWithDeclaredDeviation
    } else {
        Disposition::MethodConformantPendingAuthenticatedReplay
    };

    let method_contract_conformant =
        disposition == Disposition::MethodConformantPendingAuthenticatedReplay;
    AuditReport {
        disposition: disposition.clone(),
        scientific_result: scientific_result.clone(),
        permissions: ClaimPermissions {
            method_contract_conformant,
            // The supplied replay identity/version is only an anti-substitution check.
            // This harness cannot authenticate the process or establish OS/service isolation.
            // #13818 must grant reproduction status only after authenticated independent replay.
            may_claim_reference_protocol_reproduced: false,
            // Method fidelity and replay cannot establish scientific support.
            // Only a separate scientific adjudicator may grant that claim permission.
            may_claim_scientific_result_supported: false,
        },
        checks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h(ch: char) -> String {
        ch.to_string().repeat(64)
    }

    fn contract() -> MethodContract {
        let split = h('b');
        MethodContract {
            contract_id: "study-2026-001".into(),
            contract_sha256: h('a'),
            reference_claim_id: "claim-method-effect-size".into(),
            reference_claim_sha256: h('c'),
            reference_source_id: "paper-2026-001".into(),
            reference_artifact_sha256: h('b'),
            reference_passage_sha256: h('c'),
            review: ProtocolReview {
                approved: true,
                reviewer_id: "independent-protocol-reviewer".into(),
                review_sha256: h('d'),
            },
            replay_verifier: ReplayVerifierContract {
                verifier_id: "independent-replay-v1".into(),
                verifier_sha256: h('8'),
            },
            dataset: DatasetContract {
                dataset_id: "dataset-chemistry-x".into(),
                version: "v3.2".into(),
                artifact_sha256: h('e'),
                split_manifest_sha256: split.clone(),
                train_records: 1_000,
                validation_records: 200,
                test_records: 200,
            },
            preprocessing: PreprocessingContract {
                pipeline_sha256: h('f'),
                fit_scope: FitScope::TrainingOnly,
                fitted_on_split_manifest_sha256: split,
                fitted_record_count: 1_000,
            },
            required_components: vec![
                ComponentContract {
                    role: "model".into(),
                    implementation_sha256: h('1'),
                    configuration_sha256: h('9'),
                },
                ComponentContract {
                    role: "optimizer".into(),
                    implementation_sha256: h('2'),
                    configuration_sha256: h('8'),
                },
            ],
            required_baselines: vec![
                BaselineContract { baseline_id: "linear-reference".into(), configuration_sha256: h('3') },
            ],
            required_metrics: vec![
                MetricContract { metric_id: "heldout-mae".into(), definition_sha256: h('4') },
            ],
            budget: BudgetContract {
                policy_sha256: h('5'),
                required_epochs: 50,
                max_training_records: 1_000,
                max_wall_time_ms: 600_000,
                max_peak_memory_bytes: 8_000_000_000,
            },
            required_outputs: vec!["predictions.csv".into(), "metrics.json".into()],
        }
    }

    fn receipt(contract: &MethodContract) -> ExecutionReceipt {
        let outputs = vec![
            OutputArtifact { artifact_id: "predictions.csv".into(), artifact_sha256: h('6') },
            OutputArtifact { artifact_id: "metrics.json".into(), artifact_sha256: h('7') },
        ];
        ExecutionReceipt {
            execution_id: "run-001".into(),
            method_contract_sha256: contract.contract_sha256.clone(),
            execution_started: true,
            execution_finished: true,
            producer_asserted_success: true,
            dataset_id: contract.dataset.dataset_id.clone(),
            dataset_version: contract.dataset.version.clone(),
            dataset_artifact_sha256: contract.dataset.artifact_sha256.clone(),
            split_manifest_sha256: contract.dataset.split_manifest_sha256.clone(),
            train_records: 1_000,
            validation_records: 200,
            test_records: 200,
            preprocessing_pipeline_sha256: contract.preprocessing.pipeline_sha256.clone(),
            preprocessing_fit_scope: FitScope::TrainingOnly,
            preprocessing_fit_split_manifest_sha256: contract.preprocessing.fitted_on_split_manifest_sha256.clone(),
            preprocessing_fitted_record_count: 1_000,
            components: vec![
                ComponentUse {
                    role: "model".into(),
                    implementation_sha256: h('1'),
                    configuration_sha256: h('9'),
                },
                ComponentUse {
                    role: "optimizer".into(),
                    implementation_sha256: h('2'),
                    configuration_sha256: h('8'),
                },
            ],
            baselines: vec![
                BaselineUse { baseline_id: "linear-reference".into(), configuration_sha256: h('3') },
            ],
            metrics: vec![
                MetricUse { metric_id: "heldout-mae".into(), definition_sha256: h('4') },
            ],
            budget_policy_sha256: contract.budget.policy_sha256.clone(),
            epochs_executed: 50,
            training_records_used: 1_000,
            wall_time_ms: 420_000,
            peak_memory_bytes: 4_000_000_000,
            outputs: outputs.clone(),
            replay: ReplayReceipt {
                outcome: ReplayOutcome::Passed,
                verifier_id: contract.replay_verifier.verifier_id.clone(),
                verifier_sha256: contract.replay_verifier.verifier_sha256.clone(),
                replayed_contract_sha256: contract.contract_sha256.clone(),
                replayed_outputs: outputs,
            },
            scientific_result: ScientificResult::Supported,
            declared_deviations: Vec::new(),
        }
    }

    fn disposition(contract: &MethodContract, receipt: &ExecutionReceipt) -> Disposition {
        audit_method(contract, receipt).disposition
    }

    #[test]
    fn exact_method_with_matching_unattested_replay_is_only_conformant() {
        let c = contract();
        let r = receipt(&c);
        let report = audit_method(&c, &r);
        assert!(report.permissions.method_contract_conformant);
        assert_eq!(report.disposition, Disposition::MethodConformantPendingAuthenticatedReplay);
        assert!(!report.permissions.may_claim_reference_protocol_reproduced);
        assert!(!report.permissions.may_claim_scientific_result_supported);
    }

    #[test]
    fn replay_verifier_identity_must_match_reviewed_contract() {
        let c = contract();
        let mut r = receipt(&c);
        r.replay.verifier_id = "candidate-self-review".into();
        let report = audit_method(&c, &r);
        assert_eq!(report.disposition, Disposition::Unresolved);
        assert!(!report.permissions.may_claim_reference_protocol_reproduced);
    }

    #[test]
    fn replay_verifier_implementation_must_match_reviewed_contract() {
        let c = contract();
        let mut r = receipt(&c);
        r.replay.verifier_sha256 = h('9');
        let report = audit_method(&c, &r);
        assert_eq!(report.disposition, Disposition::Unresolved);
        assert!(!report.permissions.may_claim_reference_protocol_reproduced);
    }

    #[test]
    fn protocol_reviewer_cannot_also_be_the_replay_verifier() {
        let mut c = contract();
        c.replay_verifier.verifier_id = c.review.reviewer_id.clone();
        let mut r = receipt(&c);
        r.replay.verifier_id = c.replay_verifier.verifier_id.clone();
        let report = audit_method(&c, &r);
        assert_eq!(report.disposition, Disposition::Unresolved);
        assert!(!report.permissions.may_claim_reference_protocol_reproduced);
    }

    #[test]
    fn producer_success_flag_is_not_a_verification() {
        let c = contract();
        let mut r = receipt(&c);
        r.producer_asserted_success = true;
        r.replay.outcome = ReplayOutcome::NotRun;
        let report = audit_method(&c, &r);
        assert_eq!(report.disposition, Disposition::Unresolved);
        assert!(!report.permissions.may_claim_reference_protocol_reproduced);
    }

    #[test]
    fn declared_dataset_downscale_is_an_exploratory_deviation() {
        let c = contract();
        let mut r = receipt(&c);
        r.train_records = 500;
        r.training_records_used = 500;
        r.preprocessing_fitted_record_count = 500;
        r.declared_deviations.push(DeclaredDeviation {
            check_id: "dataset.counts".into(),
            rationale: "Exploratory half-size sensitivity run; not a reproduction.".into(),
        });
        r.declared_deviations.push(DeclaredDeviation {
            check_id: "preprocessing.fit".into(),
            rationale: "Preprocessing refit only on the declared half-size training subset.".into(),
        });
        r.declared_deviations.push(DeclaredDeviation {
            check_id: "budget.training_records".into(),
            rationale: "Training rows were deliberately reduced for this exploratory variant.".into(),
        });
        assert_eq!(disposition(&c, &r), Disposition::ExecutedWithDeclaredDeviation);
        assert!(!audit_method(&c, &r).permissions.may_claim_reference_protocol_reproduced);
    }

    #[test]
    fn silent_dataset_downscale_is_unresolved() {
        let c = contract();
        let mut r = receipt(&c);
        r.train_records = 500;
        r.training_records_used = 500;
        r.preprocessing_fitted_record_count = 500;
        assert_eq!(disposition(&c, &r), Disposition::Unresolved);
    }

    #[test]
    fn split_manifest_change_is_detected() {
        let c = contract();
        let mut r = receipt(&c);
        r.split_manifest_sha256 = h('9');
        assert_eq!(disposition(&c, &r), Disposition::Unresolved);
    }

    #[test]
    fn preprocessing_fit_on_all_records_is_not_faithful() {
        let c = contract();
        let mut r = receipt(&c);
        r.preprocessing_fit_scope = FitScope::AllRecords;
        r.preprocessing_fitted_record_count = 1_400;
        assert_eq!(disposition(&c, &r), Disposition::Unresolved);
    }

    #[test]
    fn component_substitution_requires_explicit_deviation_and_stays_non_reproduction() {
        let c = contract();
        let mut r = receipt(&c);
        r.components[0].implementation_sha256 = h('a');
        r.declared_deviations.push(DeclaredDeviation {
            check_id: "method.components".into(),
            rationale: "Alternative model implementation used for a separately labelled ablation.".into(),
        });
        assert_eq!(disposition(&c, &r), Disposition::ExecutedWithDeclaredDeviation);
    }

    #[test]
    fn unreviewed_extra_component_is_not_faithful() {
        let c = contract();
        let mut r = receipt(&c);
        r.components.push(ComponentUse {
            role: "lookup_oracle".into(),
            implementation_sha256: h('9'),
            configuration_sha256: h('a'),
        });
        assert_eq!(disposition(&c, &r), Disposition::Unresolved);
    }

    #[test]
    fn declared_deviation_cannot_authorize_training_cap_overrun() {
        let c = contract();
        let mut r = receipt(&c);
        r.training_records_used = c.budget.max_training_records + 1;
        r.declared_deviations.push(DeclaredDeviation {
            check_id: "budget.training_records".into(),
            rationale: "Exploratory enlarged training set.".into(),
        });
        assert_eq!(disposition(&c, &r), Disposition::Unresolved);
    }

    #[test]
    fn unreviewed_extra_baseline_is_not_faithful() {
        let c = contract();
        let mut r = receipt(&c);
        r.baselines.push(BaselineUse {
            baseline_id: "unregistered-oracle".into(),
            configuration_sha256: h('9'),
        });
        assert_eq!(disposition(&c, &r), Disposition::Unresolved);
    }

    #[test]
    fn unreviewed_extra_metric_is_not_faithful() {
        let c = contract();
        let mut r = receipt(&c);
        r.metrics.push(MetricUse {
            metric_id: "posthoc-metric".into(),
            definition_sha256: h('9'),
        });
        assert_eq!(disposition(&c, &r), Disposition::Unresolved);
    }

    #[test]
    fn missing_baseline_is_detected() {
        let c = contract();
        let mut r = receipt(&c);
        r.baselines.clear();
        assert_eq!(disposition(&c, &r), Disposition::Unresolved);
    }

    #[test]
    fn changed_metric_definition_is_detected() {
        let c = contract();
        let mut r = receipt(&c);
        r.metrics[0].definition_sha256 = h('a');
        assert_eq!(disposition(&c, &r), Disposition::Unresolved);
    }

    #[test]
    fn over_budget_execution_is_unresolved_even_when_declared() {
        let c = contract();
        let mut r = receipt(&c);
        r.wall_time_ms = c.budget.max_wall_time_ms + 1;
        r.declared_deviations.push(DeclaredDeviation {
            check_id: "budget.resources".into(),
            rationale: "The run exceeded the declared compute envelope.".into(),
        });
        assert_eq!(disposition(&c, &r), Disposition::Unresolved);
    }

    #[test]
    fn missing_required_output_is_unresolved() {
        let c = contract();
        let mut r = receipt(&c);
        r.outputs.pop();
        assert_eq!(disposition(&c, &r), Disposition::Unresolved);
    }

    #[test]
    fn failed_independent_replay_is_unresolved() {
        let c = contract();
        let mut r = receipt(&c);
        r.replay.outcome = ReplayOutcome::Failed;
        assert_eq!(disposition(&c, &r), Disposition::Unresolved);
    }

    #[test]
    fn execution_without_start_is_not_executed() {
        let c = contract();
        let mut r = receipt(&c);
        r.execution_started = false;
        r.scientific_result = ScientificResult::Supported;
        let report = audit_method(&c, &r);
        assert_eq!(report.disposition, Disposition::NotExecuted);
        assert_eq!(report.scientific_result, ScientificResult::NotEvaluated);
        assert!(!report.permissions.method_contract_conformant);
        assert!(!report.permissions.may_claim_reference_protocol_reproduced);
        assert!(!report.permissions.may_claim_scientific_result_supported);
    }

    #[test]
    fn reviewed_transductive_fit_scope_is_conformant_but_not_authenticated_reproduction() {
        let mut c = contract();
        c.preprocessing.fit_scope = FitScope::AllRecords;
        c.preprocessing.fitted_record_count = 1_400;
        let mut r = receipt(&c);
        r.preprocessing_fit_scope = FitScope::AllRecords;
        r.preprocessing_fitted_record_count = 1_400;
        let report = audit_method(&c, &r);
        assert!(report.permissions.method_contract_conformant);
        assert_eq!(report.disposition, Disposition::MethodConformantPendingAuthenticatedReplay);
        assert!(!report.permissions.may_claim_reference_protocol_reproduced);
    }

    #[test]
    fn producer_supported_flag_cannot_authorize_scientific_support_claim() {
        let c = contract();
        let mut r = receipt(&c);
        r.scientific_result = ScientificResult::Supported;
        let report = audit_method(&c, &r);
        assert!(report.permissions.method_contract_conformant);
        assert_eq!(report.disposition, Disposition::MethodConformantPendingAuthenticatedReplay);
        assert_eq!(report.scientific_result, ScientificResult::Supported);
        assert!(!report.permissions.may_claim_scientific_result_supported);
    }

    #[test]
    fn faithful_method_does_not_guarantee_scientific_support() {
        let c = contract();
        let mut r = receipt(&c);
        r.scientific_result = ScientificResult::Unsupported;
        let report = audit_method(&c, &r);
        assert!(report.permissions.method_contract_conformant);
        assert_eq!(report.disposition, Disposition::MethodConformantPendingAuthenticatedReplay);
        assert!(!report.permissions.may_claim_reference_protocol_reproduced);
        assert!(!report.permissions.may_claim_scientific_result_supported);
    }

    #[test]
    fn component_configuration_hash_is_part_of_method_fidelity() {
        let c = contract();
        let mut r = receipt(&c);
        r.components[0].configuration_sha256 = h('a');
        assert_eq!(disposition(&c, &r), Disposition::Unresolved);
    }

    #[test]
    fn independent_replay_must_reproduce_exact_outputs() {
        let c = contract();
        let mut r = receipt(&c);
        r.replay.replayed_outputs[0].artifact_sha256 = h('a');
        assert_eq!(disposition(&c, &r), Disposition::Unresolved);
    }

    #[test]
    fn method_contract_requires_source_claim_and_passage_anchors() {
        let mut c = contract();
        c.reference_source_id.clear();
        let r = receipt(&c);
        assert_eq!(disposition(&c, &r), Disposition::Unresolved);
    }

    #[test]
    fn partition_sum_overflow_invalidates_reference_contract() {
        let mut c = contract();
        c.dataset.train_records = u64::MAX;
        c.dataset.validation_records = 1;
        c.dataset.test_records = 1;
        c.preprocessing.fitted_record_count = u64::MAX;
        c.preprocessing.fit_scope = FitScope::AllRecords;
        c.budget.max_training_records = u64::MAX;
        let mut r = receipt(&c);
        r.train_records = u64::MAX;
        r.validation_records = 1;
        r.test_records = 1;
        r.training_records_used = u64::MAX;
        r.preprocessing_fit_scope = FitScope::AllRecords;
        r.preprocessing_fitted_record_count = u64::MAX;
        assert_eq!(disposition(&c, &r), Disposition::Unresolved);
    }

    #[test]
    fn unreviewed_extra_output_artifact_is_rejected() {
        let c = contract();
        let mut r = receipt(&c);
        r.outputs.push(OutputArtifact {
            artifact_id: "unexpected-claim.json".into(),
            artifact_sha256: h('9'),
        });
        r.replay.replayed_outputs = r.outputs.clone();
        let report = audit_method(&c, &r);
        assert_eq!(report.disposition, Disposition::Unresolved);
        assert!(!report.permissions.may_claim_reference_protocol_reproduced);
    }

    #[test]
    fn output_artifact_path_traversal_identifier_is_rejected() {
        let c = contract();
        let mut r = receipt(&c);
        r.outputs[0].artifact_id = "../predictions.csv".into();
        r.replay.replayed_outputs = r.outputs.clone();
        let report = audit_method(&c, &r);
        assert_eq!(report.disposition, Disposition::Unresolved);
        assert!(!report.permissions.may_claim_reference_protocol_reproduced);
    }

    #[test]
    fn reviewed_output_allowlist_rejects_path_like_contract_identifier() {
        let mut c = contract();
        c.required_outputs[0] = "../../predictions.csv".into();
        let mut r = receipt(&c);
        r.outputs[0].artifact_id = c.required_outputs[0].clone();
        r.replay.replayed_outputs = r.outputs.clone();
        let report = audit_method(&c, &r);
        assert_eq!(report.disposition, Disposition::Unresolved);
        assert!(!report.permissions.may_claim_reference_protocol_reproduced);
    }

    #[test]
    fn duplicate_output_artifact_ids_are_rejected() {
        let c = contract();
        let mut r = receipt(&c);
        r.outputs.push(r.outputs[0].clone());
        r.replay.replayed_outputs = r.outputs.clone();
        assert_eq!(disposition(&c, &r), Disposition::Unresolved);
    }

    #[test]
    fn blank_execution_identity_is_rejected() {
        let c = contract();
        let mut r = receipt(&c);
        r.execution_id.clear();
        assert_eq!(disposition(&c, &r), Disposition::Unresolved);
    }

    #[test]
    fn declared_deviation_without_observed_mismatch_is_rejected() {
        let c = contract();
        let mut r = receipt(&c);
        r.declared_deviations.push(DeclaredDeviation {
            check_id: "dataset.counts".into(),
            rationale: "Claimed reduction, but observed counts match the reference.".into(),
        });
        assert_eq!(disposition(&c, &r), Disposition::Unresolved);
    }

    #[test]
    fn contract_without_independent_review_is_not_admissible() {
        let mut c = contract();
        c.review.approved = false;
        let r = receipt(&c);
        assert_eq!(disposition(&c, &r), Disposition::Unresolved);
    }

    #[test]
    fn invalid_digest_is_rejected() {
        let c = contract();
        let mut r = receipt(&c);
        r.outputs[0].artifact_sha256 = "not-a-digest".into();
        assert_eq!(disposition(&c, &r), Disposition::Unresolved);
    }
}
