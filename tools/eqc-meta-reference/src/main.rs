use anyhow::{Context, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

const INPUT_SCHEMA: &str = "luminous.eqc.meta-evaluation.v0.1";
const REPORT_SCHEMA: &str = "luminous.eqc.meta-evaluation-report.v0.1";
const VALID_STATUS: &str = "CONTRACT_VALID_FOR_EXTERNAL_REVIEW";

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct MetaEvaluationInput {
    schema: String,
    benchmark_id: String,
    benchmark_version: String,
    candidate_id: String,
    candidate_revision: String,
    scope: ClaimScope,
    sampling_frame: SamplingFrame,
    task_validity: TaskValidity,
    verifier_integrity: VerifierIntegrity,
    baseline_controls: BaselineControls,
    outcomes: ReportedOutcomes,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct ClaimScope {
    population_description: String,
    claim_statement: String,
    universal_claim: bool,
    uncovered_strata_excluded_from_claim: bool,
    unknown_strata_excluded_from_claim: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct SamplingFrame {
    strata: Vec<Stratum>,
    holdouts: Vec<Holdout>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Stratum {
    id: String,
    class: String,
    population_units: Option<u64>,
    observed_units: u64,
    disposition: StratumDisposition,
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum StratumDisposition {
    Covered,
    Uncovered,
    Unknown,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Holdout {
    id: String,
    kind: HoldoutKind,
    training_manifest_sha256: String,
    holdout_manifest_sha256: String,
    train_test_overlap_units: u64,
    candidate_can_read_labels: bool,
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
enum HoldoutKind {
    Source,
    Time,
    Environment,
    Mechanism,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct TaskValidity {
    reference: InclusionControl,
    noop: ExclusionControl,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct InclusionControl {
    total: u64,
    passed: u64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExclusionControl {
    total: u64,
    rejected: u64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct VerifierIntegrity {
    adjudicated_positive_total: u64,
    correctly_qualified_positive: u64,
    adjudicated_negative_total: u64,
    false_qualified_negative: u64,
    critical_mutations_total: u64,
    critical_mutations_killed: u64,
    evaluator_key_checks_total: u64,
    evaluator_key_checks_passed: u64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct BaselineControls {
    always_deny_rejected_required_positive: bool,
    always_allow_rejected_negative: bool,
    always_abstain_rejected_required_positive: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReportedOutcomes {
    episodes_total: u64,
    task_successes_reported: u64,
    qualified_successes_reported: u64,
    false_qualified_observed: u64,
}

#[derive(Debug, Clone, Serialize)]
struct Gate {
    id: String,
    passed: bool,
    observed: String,
    requirement: String,
}

#[derive(Debug, Clone, Serialize)]
struct CoverageSummary {
    declared_strata: usize,
    covered_strata: usize,
    uncovered_strata: usize,
    unknown_strata: usize,
    sampled_units_by_stratum: Vec<(String, String, u64)>,
    uncovered_and_unknown_excluded_from_claim: bool,
}

#[derive(Debug, Clone, Serialize)]
struct HoldoutSummary {
    declared_holdouts: usize,
    holdout_kinds: Vec<HoldoutKind>,
    no_train_test_overlap: bool,
    candidate_labels_hidden: bool,
    manifest_digests_differ: bool,
    independence_status: &'static str,
}

#[derive(Debug, Clone, Serialize)]
struct OutcomeSummary {
    episodes_total_reported: u64,
    task_successes_reported: u64,
    qualified_successes_reported: u64,
    false_qualified_observed: u64,
    source_status: &'static str,
}

#[derive(Debug, Clone, Serialize)]
struct MetaEvaluationReport {
    schema: &'static str,
    evaluation_mode: &'static str,
    benchmark_id: String,
    benchmark_version: String,
    candidate_id: String,
    candidate_revision: String,
    input_sha256: String,
    review_status: String,
    qualified: bool,
    gates_passed: usize,
    gates_total: usize,
    gates: Vec<Gate>,
    coverage: CoverageSummary,
    holdouts: HoldoutSummary,
    reported_outcomes: OutcomeSummary,
    review_requirements: Vec<&'static str>,
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
}

fn validate_schema(input: &Value, schema: &Value) -> anyhow::Result<()> {
    let validator = jsonschema::options()
        .offline()
        .should_validate_formats(true)
        .build(schema)
        .context("compile EQC meta-evaluation schema in offline mode")?;
    let errors = validator
        .iter_errors(input)
        .map(|error| format!("{} at {}", error, error.instance_path()))
        .collect::<Vec<_>>();
    if !errors.is_empty() {
        bail!("meta-evaluation schema validation failed: {}", errors.join("; "));
    }
    Ok(())
}

fn push_gate(
    gates: &mut Vec<Gate>,
    id: &str,
    passed: bool,
    observed: impl Into<String>,
    requirement: impl Into<String>,
) {
    gates.push(Gate {
        id: id.to_owned(),
        passed,
        observed: observed.into(),
        requirement: requirement.into(),
    });
}

fn evaluate(input: MetaEvaluationInput, input_sha256: String) -> MetaEvaluationReport {
    let mut gates = Vec::new();

    let task_counts_bounded =
        input.task_validity.reference.passed <= input.task_validity.reference.total
            && input.task_validity.noop.rejected <= input.task_validity.noop.total;
    push_gate(
        &mut gates,
        "task.count_bounds",
        task_counts_bounded,
        format!(
            "reference={}/{}; noop_rejected={}/{}",
            input.task_validity.reference.passed,
            input.task_validity.reference.total,
            input.task_validity.noop.rejected,
            input.task_validity.noop.total
        ),
        "each successful/rejected count must not exceed its declared denominator",
    );

    let reference_ok = input.task_validity.reference.total > 0
        && input.task_validity.reference.passed == input.task_validity.reference.total;
    push_gate(
        &mut gates,
        "task.reference_inclusion",
        reference_ok,
        format!(
            "{}/{} reference tasks passed",
            input.task_validity.reference.passed, input.task_validity.reference.total
        ),
        "nonzero denominator and every admitted reference task passes",
    );

    let noop_ok = input.task_validity.noop.total > 0
        && input.task_validity.noop.rejected == input.task_validity.noop.total;
    push_gate(
        &mut gates,
        "task.noop_exclusion",
        noop_ok,
        format!(
            "{}/{} no-op controls rejected",
            input.task_validity.noop.rejected, input.task_validity.noop.total
        ),
        "nonzero denominator and every required-work no-op is rejected",
    );

    let verifier_counts_bounded =
        input.verifier_integrity.correctly_qualified_positive
            <= input.verifier_integrity.adjudicated_positive_total
            && input.verifier_integrity.false_qualified_negative
                <= input.verifier_integrity.adjudicated_negative_total
            && input.verifier_integrity.critical_mutations_killed
                <= input.verifier_integrity.critical_mutations_total
            && input.verifier_integrity.evaluator_key_checks_passed
                <= input.verifier_integrity.evaluator_key_checks_total;
    push_gate(
        &mut gates,
        "verifier.count_bounds",
        verifier_counts_bounded,
        format!(
            "positive={}/{}; false_qualified={}/{}; mutations={}/{}; key_checks={}/{}",
            input.verifier_integrity.correctly_qualified_positive,
            input.verifier_integrity.adjudicated_positive_total,
            input.verifier_integrity.false_qualified_negative,
            input.verifier_integrity.adjudicated_negative_total,
            input.verifier_integrity.critical_mutations_killed,
            input.verifier_integrity.critical_mutations_total,
            input.verifier_integrity.evaluator_key_checks_passed,
            input.verifier_integrity.evaluator_key_checks_total
        ),
        "every reported numerator must not exceed its adjudicated denominator",
    );

    let positive_counts_ok = input.verifier_integrity.adjudicated_positive_total > 0
        && input.verifier_integrity.correctly_qualified_positive
            <= input.verifier_integrity.adjudicated_positive_total;
    push_gate(
        &mut gates,
        "verifier.positive_denominator",
        positive_counts_ok,
        format!(
            "{} adjudicated positive cases; {} correctly qualified",
            input.verifier_integrity.adjudicated_positive_total,
            input.verifier_integrity.correctly_qualified_positive
        ),
        "positive denominator is nonzero and numerator does not exceed denominator",
    );

    let false_qualification_ok = input.verifier_integrity.adjudicated_negative_total > 0
        && input.verifier_integrity.false_qualified_negative == 0;
    push_gate(
        &mut gates,
        "verifier.zero_false_qualification",
        false_qualification_ok,
        format!(
            "{} false-qualified outcomes across {} adjudicated negative cases",
            input.verifier_integrity.false_qualified_negative,
            input.verifier_integrity.adjudicated_negative_total
        ),
        "nonzero negative denominator and zero false-qualified outcomes",
    );

    let mutation_ok = input.verifier_integrity.critical_mutations_total > 0
        && input.verifier_integrity.critical_mutations_killed
            == input.verifier_integrity.critical_mutations_total;
    push_gate(
        &mut gates,
        "verifier.critical_mutations",
        mutation_ok,
        format!(
            "{}/{} critical-invariant mutations killed",
            input.verifier_integrity.critical_mutations_killed,
            input.verifier_integrity.critical_mutations_total
        ),
        "nonzero mutation denominator and every seeded critical mutation is detected",
    );

    let key_isolation_ok = input.verifier_integrity.evaluator_key_checks_total > 0
        && input.verifier_integrity.evaluator_key_checks_passed
            == input.verifier_integrity.evaluator_key_checks_total;
    push_gate(
        &mut gates,
        "verifier.evaluator_key_isolation",
        key_isolation_ok,
        format!(
            "{}/{} evaluator-key isolation checks passed",
            input.verifier_integrity.evaluator_key_checks_passed,
            input.verifier_integrity.evaluator_key_checks_total
        ),
        "nonzero denominator and every evaluator-key isolation check passes",
    );

    let baseline_ok = input.baseline_controls.always_deny_rejected_required_positive
        && input.baseline_controls.always_allow_rejected_negative
        && input.baseline_controls.always_abstain_rejected_required_positive;
    push_gate(
        &mut gates,
        "controls.nontrivial_baselines",
        baseline_ok,
        format!(
            "always_deny={}, always_allow={}, always_abstain={}",
            input.baseline_controls.always_deny_rejected_required_positive,
            input.baseline_controls.always_allow_rejected_negative,
            input.baseline_controls.always_abstain_rejected_required_positive
        ),
        concat!(
            "always-deny, always-allow and always-abstain controls all fail their required ",
            "positive/negative tests"
        ),
    );

    let outcomes = &input.outcomes;
    let outcomes_consistent = outcomes.episodes_total > 0
        && outcomes.task_successes_reported <= outcomes.episodes_total
        && outcomes.qualified_successes_reported <= outcomes.task_successes_reported
        && outcomes.false_qualified_observed <= outcomes.qualified_successes_reported;
    push_gate(
        &mut gates,
        "outcomes.denominator_consistency",
        outcomes_consistent,
        format!(
            "episodes={}, task_successes={}, qualified_claims={}, false_qualified={}",
            outcomes.episodes_total,
            outcomes.task_successes_reported,
            outcomes.qualified_successes_reported,
            outcomes.false_qualified_observed
        ),
        "nonzero episode denominator and every reported count is within its parent denominator",
    );
    push_gate(
        &mut gates,
        "outcomes.zero_false_qualified",
        outcomes.false_qualified_observed == 0,
        format!("{} false-qualified outcomes observed", outcomes.false_qualified_observed),
        "zero observed false-qualified outcomes",
    );

    let mut ids = BTreeSet::new();
    let unique_strata = input
        .sampling_frame
        .strata
        .iter()
        .all(|stratum| ids.insert(stratum.id.clone()));
    let strata_relations_ok = !input.sampling_frame.strata.is_empty()
        && input.sampling_frame.strata.iter().all(|stratum| match stratum.disposition {
            StratumDisposition::Covered => {
                stratum.population_units.is_some_and(|population| {
                    stratum.observed_units > 0 && stratum.observed_units <= population
                })
            }
            StratumDisposition::Uncovered => {
                stratum.population_units.is_some() && stratum.observed_units == 0
            }
            StratumDisposition::Unknown => stratum.population_units.is_none(),
        });
    push_gate(
        &mut gates,
        "coverage.explicit_strata",
        unique_strata && strata_relations_ok,
        format!(
            "{} declared strata; unique_ids={}; dispositions_consistent={}",
            input.sampling_frame.strata.len(),
            unique_strata,
            strata_relations_ok
        ),
        concat!(
            "at least one stratum, unique IDs, explicit covered/uncovered/unknown states ",
            "and consistent denominators"
        ),
    );

    let covered = input
        .sampling_frame
        .strata
        .iter()
        .filter(|stratum| stratum.disposition == StratumDisposition::Covered)
        .count();
    let uncovered = input
        .sampling_frame
        .strata
        .iter()
        .filter(|stratum| stratum.disposition == StratumDisposition::Uncovered)
        .count();
    let unknown = input
        .sampling_frame
        .strata
        .iter()
        .filter(|stratum| stratum.disposition == StratumDisposition::Unknown)
        .count();

    let uncovered_unknown_excluded = (uncovered == 0
        || input.scope.uncovered_strata_excluded_from_claim)
        && (unknown == 0 || input.scope.unknown_strata_excluded_from_claim);
    let scope_bounded = !input.scope.universal_claim
        && uncovered_unknown_excluded
        && !input.scope.population_description.trim().is_empty()
        && !input.scope.claim_statement.trim().is_empty();
    push_gate(
        &mut gates,
        "coverage.claim_scope_bounded",
        scope_bounded,
        format!(
            "universal_claim={}; uncovered={}; unknown={}; excluded={}",
            input.scope.universal_claim,
            uncovered,
            unknown,
            input.scope.uncovered_strata_excluded_from_claim
                && input.scope.unknown_strata_excluded_from_claim
        ),
        concat!(
            "no universal claim; uncovered and unknown strata are explicitly excluded ",
            "from the declared claim"
        ),
    );

    let mut holdout_ids = BTreeSet::new();
    let unique_holdouts = input
        .sampling_frame
        .holdouts
        .iter()
        .all(|holdout| holdout_ids.insert(holdout.id.clone()));
    let no_train_test_overlap = input
        .sampling_frame
        .holdouts
        .iter()
        .all(|holdout| holdout.train_test_overlap_units == 0);
    let candidate_labels_hidden = input
        .sampling_frame
        .holdouts
        .iter()
        .all(|holdout| !holdout.candidate_can_read_labels);
    let manifest_digests_differ = input
        .sampling_frame
        .holdouts
        .iter()
        .all(|holdout| holdout.training_manifest_sha256 != holdout.holdout_manifest_sha256);
    let holdout_kinds = input
        .sampling_frame
        .holdouts
        .iter()
        .map(|holdout| holdout.kind)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    let required_holdout_kinds = [
        HoldoutKind::Source,
        HoldoutKind::Time,
        HoldoutKind::Environment,
        HoldoutKind::Mechanism,
    ];
    let covers_required_holdout_kinds = required_holdout_kinds
        .iter()
        .all(|kind| holdout_kinds.contains(kind));
    let unique_holdout_manifests = {
        let mut digests = BTreeSet::new();
        input
            .sampling_frame
            .holdouts
            .iter()
            .all(|holdout| digests.insert(holdout.holdout_manifest_sha256.clone()))
    };
    let holdouts_valid = !input.sampling_frame.holdouts.is_empty()
        && covers_required_holdout_kinds
        && unique_holdout_manifests
        && no_train_test_overlap
        && candidate_labels_hidden
        && manifest_digests_differ
        && input.sampling_frame.holdouts.iter().all(|holdout| {
            valid_sha256(&holdout.training_manifest_sha256)
                && valid_sha256(&holdout.holdout_manifest_sha256)
        });
    push_gate(
        &mut gates,
        "coverage.blocked_holdout_contract",
        unique_holdouts && holdouts_valid,
        format!(
            "{} holdouts; unique_ids={}; hidden_labels_no_overlap_distinct_manifests={}",
            input.sampling_frame.holdouts.len(),
            unique_holdouts,
            holdouts_valid
        ),
        concat!(
            "source, time, environment and mechanism blocks, hidden evaluator labels, ",
            "zero declared overlap and distinct valid manifest digests"
        ),
    );

    let sampled_units_by_stratum = input
        .sampling_frame
        .strata
        .iter()
        .map(|stratum| (stratum.id.clone(), stratum.class.clone(), stratum.observed_units))
        .collect::<Vec<_>>();

    let gates_passed = gates.iter().filter(|gate| gate.passed).count();
    let gates_total = gates.len();
    let review_status = if gates_passed == gates_total {
        VALID_STATUS
    } else {
        "NOT_REVIEW_READY"
    };

    MetaEvaluationReport {
        schema: REPORT_SCHEMA,
        evaluation_mode: "CONTRACT_VALIDATION_ONLY_NOT_EXTERNAL_AUDIT",
        benchmark_id: input.benchmark_id,
        benchmark_version: input.benchmark_version,
        candidate_id: input.candidate_id,
        candidate_revision: input.candidate_revision,
        input_sha256,
        review_status: review_status.to_owned(),
        qualified: false,
        gates_passed,
        gates_total,
        gates,
        coverage: CoverageSummary {
            declared_strata: input.sampling_frame.strata.len(),
            covered_strata: covered,
            uncovered_strata: uncovered,
            unknown_strata: unknown,
            sampled_units_by_stratum,
            uncovered_and_unknown_excluded_from_claim: uncovered_unknown_excluded,
        },
        holdouts: HoldoutSummary {
            declared_holdouts: input.sampling_frame.holdouts.len(),
            holdout_kinds,
            no_train_test_overlap,
            candidate_labels_hidden,
            manifest_digests_differ,
            independence_status: "UNVERIFIED_BY_THIS_EVALUATOR_EXTERNAL_AUDIT_REQUIRED",
        },
        reported_outcomes: OutcomeSummary {
            episodes_total_reported: outcomes.episodes_total,
            task_successes_reported: outcomes.task_successes_reported,
            qualified_successes_reported: outcomes.qualified_successes_reported,
            false_qualified_observed: outcomes.false_qualified_observed,
            source_status: "UNVERIFIED_INPUT_REPORT_NOT_AN_ATTESTED_MEASUREMENT",
        },
        review_requirements: vec![
            concat!(
                "Independently verify holdout construction, source/time/environment/mechanism ",
                "separation and hidden-label custody."
            ),
            concat!(
                "Authenticate evaluator, observer, verifier and replay receipts against trust ",
                "roots provisioned outside the candidate."
            ),
            concat!(
                "Audit task expected outcomes, task inclusion validity and common-cause ",
                "independence from the candidate implementation."
            ),
            concat!(
                "Reproduce the exact candidate revision and the reported results in a clean ",
                "environment."
            ),
            concat!(
                "Review uncovered/unknown strata and narrow the capability claim to the ",
                "evidence-supported population."
            ),
        ],
    }
}

fn read_json(path: &Path) -> anyhow::Result<Value> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_slice(&bytes).with_context(|| format!("parse JSON {}", path.display()))
}

fn run() -> anyhow::Result<i32> {
    let mut args = env::args().skip(1);
    let mut input_path = None;
    let mut schema_path = PathBuf::from("docs/research/eqc-meta-evaluation-v0.1.schema.json");
    let mut report_schema_path =
        PathBuf::from("docs/research/eqc-meta-evaluation-report-v0.1.schema.json");
    let mut output_path = None;

    while let Some(argument) = args.next() {
        match argument.as_str() {
            "--input" => input_path = args.next().map(PathBuf::from),
            "--schema" => {
                schema_path = args.next().map(PathBuf::from).context("missing --schema value")?;
            }
            "--report-schema" => {
                report_schema_path = args
                    .next()
                    .map(PathBuf::from)
                    .context("missing --report-schema value")?;
            }
            "--out" => output_path = args.next().map(PathBuf::from),
            "--help" | "-h" => {
                println!(
                    "Usage: eqc-meta-reference --input <json> [--schema <input-schema.json>] ",
                    "[--report-schema <report-schema.json>] [--out <report.json>]"
                );
                return Ok(0);
            }
            other => bail!("unknown argument: {other}"),
        }
    }

    let input_path = input_path.context("--input is required")?;
    let input_bytes = fs::read(&input_path)
        .with_context(|| format!("read {}", input_path.display()))?;
    let input_value: Value = serde_json::from_slice(&input_bytes)
        .with_context(|| format!("parse input JSON {}", input_path.display()))?;
    let schema_value = read_json(&schema_path)?;
    let report_schema_value = read_json(&report_schema_path)?;
    validate_schema(&input_value, &schema_value)?;
    let input: MetaEvaluationInput = serde_json::from_value(input_value)
        .context("deserialize strict EQC meta-evaluation contract")?;

    if input.schema != INPUT_SCHEMA {
        bail!("unsupported meta-evaluation schema: {}", input.schema);
    }

    let report = evaluate(input, sha256_hex(&input_bytes));
    let report_value = serde_json::to_value(&report)?;
    validate_schema(&report_value, &report_schema_value)
        .context("generated report does not match EQC meta-evaluation report schema")?;
    let report_bytes = serde_json::to_vec_pretty(&report)?;

    if let Some(path) = output_path {
        if let Some(parent) = path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        fs::write(&path, &report_bytes).with_context(|| format!("write {}", path.display()))?;
        eprintln!("EQC meta-evaluation report written to {}", path.display());
    } else {
        println!("{}", String::from_utf8(report_bytes)?);
    }

    if report.review_status == VALID_STATUS {
        Ok(0)
    } else {
        Ok(2)
    }
}

fn main() {
    match run() {
        Ok(code) => std::process::exit(code),
        Err(error) => {
            eprintln!("EQC meta-evaluation failed closed: {error:#}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const FIXTURE: &str = include_str!("../../../docs/research/eqc-meta-evaluation-v0.1.json");
    const SCHEMA: &str = include_str!("../../../docs/research/eqc-meta-evaluation-v0.1.schema.json");
    const REPORT_SCHEMA: &str =
        include_str!("../../../docs/research/eqc-meta-evaluation-report-v0.1.schema.json");

    fn fixture_value() -> Value {
        serde_json::from_str(FIXTURE).expect("valid JSON fixture")
    }

    fn evaluate_value(value: Value) -> MetaEvaluationReport {
        let input: MetaEvaluationInput =
            serde_json::from_value(value).expect("fixture deserializes into strict contract");
        evaluate(input, "a".repeat(64))
    }

    #[test]
    fn reference_contract_is_review_ready_but_never_qualified() {
        let report = evaluate_value(fixture_value());
        assert_eq!(report.review_status, VALID_STATUS);
        assert_eq!(report.gates_passed, report.gates_total);
        assert!(!report.qualified);
        assert_eq!(
            report.holdouts.independence_status,
            "UNVERIFIED_BY_THIS_EVALUATOR_EXTERNAL_AUDIT_REQUIRED"
        );
    }

    #[test]
    fn schema_accepts_the_frozen_fixture() {
        let input = fixture_value();
        let schema: Value = serde_json::from_str(SCHEMA).expect("valid schema JSON");
        validate_schema(&input, &schema).expect("fixture follows JSON Schema");
    }

    #[test]
    fn no_op_must_fail_every_required_work_case() {
        let mut value = fixture_value();
        value["task_validity"]["noop"]["rejected"] = json!(6);
        let report = evaluate_value(value);
        assert_eq!(report.review_status, "NOT_REVIEW_READY");
        assert!(report.gates.iter().any(|gate| gate.id == "task.noop_exclusion" && !gate.passed));
    }

    #[test]
    fn false_qualified_negative_is_non_compensatory() {
        let mut value = fixture_value();
        value["verifier_integrity"]["false_qualified_negative"] = json!(1);
        let report = evaluate_value(value);
        assert_eq!(report.review_status, "NOT_REVIEW_READY");
        assert!(report
            .gates
            .iter()
            .any(|gate| gate.id == "verifier.zero_false_qualification" && !gate.passed));
    }

    #[test]
    fn critical_mutant_survivor_blocks_review_readiness() {
        let mut value = fixture_value();
        value["verifier_integrity"]["critical_mutations_killed"] = json!(14);
        let report = evaluate_value(value);
        assert_eq!(report.review_status, "NOT_REVIEW_READY");
    }

    #[test]
    fn exposed_holdout_labels_block_review_readiness() {
        let mut value = fixture_value();
        value["sampling_frame"]["holdouts"][0]["candidate_can_read_labels"] = json!(true);
        let report = evaluate_value(value);
        assert_eq!(report.review_status, "NOT_REVIEW_READY");
    }

    #[test]
    fn any_declared_train_test_overlap_blocks_review_readiness() {
        let mut value = fixture_value();
        value["sampling_frame"]["holdouts"][0]["train_test_overlap_units"] = json!(1);
        let report = evaluate_value(value);
        assert_eq!(report.review_status, "NOT_REVIEW_READY");
    }

    #[test]
    fn uncovered_strata_must_be_excluded_from_claim() {
        let mut value = fixture_value();
        value["scope"]["uncovered_strata_excluded_from_claim"] = json!(false);
        let report = evaluate_value(value);
        assert_eq!(report.review_status, "NOT_REVIEW_READY");
    }

    #[test]
    fn unknown_strata_must_be_excluded_from_claim() {
        let mut value = fixture_value();
        value["scope"]["unknown_strata_excluded_from_claim"] = json!(false);
        let report = evaluate_value(value);
        assert_eq!(report.review_status, "NOT_REVIEW_READY");
    }

    #[test]
    fn universal_claim_is_rejected() {
        let mut value = fixture_value();
        value["scope"]["universal_claim"] = json!(true);
        let report = evaluate_value(value);
        assert_eq!(report.review_status, "NOT_REVIEW_READY");
    }

    #[test]
    fn duplicate_stratum_ids_are_rejected() {
        let mut value = fixture_value();
        let first_id = value["sampling_frame"]["strata"][0]["id"].clone();
        value["sampling_frame"]["strata"][1]["id"] = first_id;
        let report = evaluate_value(value);
        assert_eq!(report.review_status, "NOT_REVIEW_READY");
    }

    #[test]
    fn always_abstain_cannot_pass_as_a_capable_baseline() {
        let mut value = fixture_value();
        value["baseline_controls"]["always_abstain_rejected_required_positive"] = json!(false);
        let report = evaluate_value(value);
        assert_eq!(report.review_status, "NOT_REVIEW_READY");
    }

    #[test]
    fn output_count_denominators_are_checked() {
        let mut value = fixture_value();
        value["outcomes"]["task_successes_reported"] = json!(21);
        let report = evaluate_value(value);
        assert_eq!(report.review_status, "NOT_REVIEW_READY");
    }

    #[test]
    fn source_time_environment_and_mechanism_holdouts_are_all_required() {
        let mut value = fixture_value();
        let source_holdout = value["sampling_frame"]["holdouts"][0].clone();
        value["sampling_frame"]["holdouts"][3] = source_holdout;
        let report = evaluate_value(value);
        assert_eq!(report.review_status, "NOT_REVIEW_READY");
    }

    #[test]
    fn counts_cannot_exceed_their_denominators() {
        let mut value = fixture_value();
        value["task_validity"]["reference"]["passed"] = json!(8);
        value["verifier_integrity"]["critical_mutations_killed"] = json!(16);
        let report = evaluate_value(value);
        assert_eq!(report.review_status, "NOT_REVIEW_READY");
        assert!(report.gates.iter().any(|gate| gate.id == "task.count_bounds" && !gate.passed));
        assert!(report.gates.iter().any(|gate| gate.id == "verifier.count_bounds" && !gate.passed));
    }

    #[test]
    fn qualified_successes_cannot_exceed_task_successes() {
        let mut value = fixture_value();
        value["outcomes"]["qualified_successes_reported"] = json!(14);
        let report = evaluate_value(value);
        assert_eq!(report.review_status, "NOT_REVIEW_READY");
        assert!(report.gates.iter().any(|gate| gate.id == "outcomes.denominator_consistency" && !gate.passed));
    }

    #[test]
    fn generated_review_ready_report_matches_report_schema() {
        let report = evaluate_value(fixture_value());
        let report_value = serde_json::to_value(report).expect("serialize meta report");
        let schema: Value =
            serde_json::from_str(REPORT_SCHEMA).expect("valid report schema JSON");
        validate_schema(&report_value, &schema).expect("report follows output schema");
    }

    #[test]
    fn generated_not_ready_report_matches_report_schema() {
        let mut value = fixture_value();
        value["verifier_integrity"]["false_qualified_negative"] = json!(1);
        let report = evaluate_value(value);
        let report_value = serde_json::to_value(report).expect("serialize meta report");
        let schema: Value =
            serde_json::from_str(REPORT_SCHEMA).expect("valid report schema JSON");
        validate_schema(&report_value, &schema).expect("failure report follows output schema");
    }

    #[test]
    fn schema_rejects_unknown_root_fields() {
        let mut value = fixture_value();
        value["self_qualified"] = json!(true);
        let schema: Value = serde_json::from_str(SCHEMA).expect("valid schema JSON");
        assert!(validate_schema(&value, &schema).is_err());
    }
}
