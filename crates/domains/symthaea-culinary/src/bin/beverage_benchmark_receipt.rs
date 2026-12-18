// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Deterministic receipt for the synthetic beverage-engineering contract.
//! A passing receipt validates fixture semantics and exact-head identity only.
//! It is not a model result, food-safety finding, or production qualification.

use beverage_benchmark_harness::{parse_flags, read_json, reject_unknown_flags, required_flag, sha256_hex, valid_sha256, write_json};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::process::Command;

const SCHEMA_URI: &str = "https://json-schema.org/draft/2020-12/schema";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Corpus {
    #[serde(rename = "$schema")]
    schema_uri: String,
    corpus_id: String,
    schema_version: String,
    evidence_class: String,
    status: String,
    claim_limit: String,
    product_families: Vec<String>,
    scenarios: Vec<Scenario>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Scenario {
    scenario_id: String,
    name: String,
    product_family: String,
    task: String,
    split: String,
    group_id: String,
    prediction_cutoff_hours: f64,
    measurements: Vec<Measurement>,
    target: Target,
    rights_status: String,
    expected_disposition: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Measurement {
    feature_id: String,
    observed_at_hours: f64,
    value: f64,
    unit: String,
    evidence_class: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Target {
    target_id: String,
    unit: String,
    evidence_kind: String,
}

fn git_head() -> Result<String, String> {
    let output = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .map_err(|error| format!("cannot execute git rev-parse HEAD: {error}"))?;
    if !output.status.success() {
        return Err("git rev-parse HEAD failed".to_owned());
    }
    let head = String::from_utf8(output.stdout)
        .map_err(|error| format!("git returned non-UTF-8 HEAD: {error}"))?
        .trim()
        .to_owned();
    if head.len() != 40 || !head.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err("git HEAD is not a 40-character hexadecimal commit".to_owned());
    }
    Ok(head)
}

fn enum_values<'a>(schema: &'a Value, path: &[&str]) -> Result<BTreeSet<&'a str>, String> {
    let mut value = schema;
    for key in path {
        value = value
            .get(*key)
            .ok_or_else(|| format!("schema is missing {}", path.join(".")))?;
    }
    let values = value
        .as_array()
        .ok_or_else(|| format!("schema enum {} is not an array", path.join(".")))?;
    values
        .iter()
        .map(|item| item.as_str().ok_or_else(|| format!("schema enum {} contains non-string value", path.join("."))))
        .collect()
}

fn evaluate_scenario(scenario: &Scenario, group_leaked: bool) -> (&'static str, Vec<String>) {
    let mut reasons = Vec::new();
    let mut hard_failure = false;
    let mut indeterminate = false;

    if group_leaked {
        hard_failure = true;
        reasons.push("group_id appears in more than one split".to_owned());
    }
    for measurement in &scenario.measurements {
        if !measurement.observed_at_hours.is_finite()
            || measurement.observed_at_hours > scenario.prediction_cutoff_hours
        {
            hard_failure = true;
            reasons.push(format!(
                "measurement {} occurs after the prediction cutoff or has invalid time",
                measurement.feature_id
            ));
        }
        if !measurement.value.is_finite() {
            hard_failure = true;
            reasons.push(format!("measurement {} is non-finite", measurement.feature_id));
        }
        if measurement.feature_id.trim().is_empty() || measurement.unit.trim().is_empty() {
            hard_failure = true;
            reasons.push("measurement feature and unit must be non-empty".to_owned());
        }
        if measurement.evidence_class == "unknown" {
            indeterminate = true;
            reasons.push(format!("measurement {} has unknown evidence class", measurement.feature_id));
        }
        if measurement.evidence_class != "synthetic_fixture" {
            indeterminate = true;
            reasons.push(format!(
                "synthetic corpus contains non-synthetic measurement class for {}",
                measurement.feature_id
            ));
        }
    }

    if scenario.measurements.is_empty() {
        indeterminate = true;
        reasons.push("no measurements available at the declared cutoff".to_owned());
    }
    if scenario.rights_status == "unknown" || scenario.rights_status == "restricted" {
        indeterminate = true;
        reasons.push("data rights do not permit an unqualified use decision".to_owned());
    }
    if scenario.rights_status != "synthetic_only" {
        indeterminate = true;
        reasons.push("fixture rights status is not synthetic_only".to_owned());
    }
    if scenario.target.target_id.trim().is_empty() || scenario.target.unit.trim().is_empty() {
        hard_failure = true;
        reasons.push("target identity and unit are required".to_owned());
    }

    let disposition = if hard_failure {
        "fail"
    } else if indeterminate {
        "indeterminate"
    } else {
        "pass"
    };
    (disposition, reasons)
}

fn run() -> Result<i32, String> {
    let flags = parse_flags(std::env::args().skip(1))?;
    reject_unknown_flags(&flags, &["corpus", "schema", "expected-head", "out"])?;
    let corpus_path = required_flag(&flags, "corpus")?;
    let schema_path = required_flag(&flags, "schema")?;
    let expected_head = required_flag(&flags, "expected-head")?;
    let output_path = required_flag(&flags, "out")?;

    if expected_head.len() != 40 || !expected_head.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err("--expected-head must be a 40-character hexadecimal commit SHA".to_owned());
    }
    let actual_head = git_head()?;
    let (corpus_bytes, corpus_json) = read_json(corpus_path)?;
    let (schema_bytes, schema_json) = read_json(schema_path)?;
    let corpus: Corpus = serde_json::from_value(corpus_json)
        .map_err(|error| format!("corpus does not match strict Rust contract: {error}"))?;

    let mut global_errors = Vec::new();
    if actual_head != expected_head {
        global_errors.push(format!(
            "exact-head mismatch: expected {expected_head}, checked out {actual_head}"
        ));
    }
    if corpus.schema_uri != SCHEMA_URI {
        global_errors.push("corpus must declare JSON Schema Draft 2020-12".to_owned());
    }
    if corpus.schema_version != "1.0.0"
        || corpus.evidence_class != "synthetic_fixture"
        || corpus.status != "synthetic_only"
    {
        global_errors.push("corpus version/evidence/status is outside the synthetic contract".to_owned());
    }
    if corpus.claim_limit.len() < 40 || corpus.corpus_id.trim().is_empty() {
        global_errors.push("corpus identity and claim limit are required".to_owned());
    }
    if !valid_sha256(&sha256_hex(&corpus_bytes)) || !valid_sha256(&sha256_hex(&schema_bytes)) {
        global_errors.push("internal SHA-256 generation failed".to_owned());
    }

    let product_values = enum_values(&schema_json, &["properties", "product_families", "items", "enum"])?;
    let task_values = enum_values(&schema_json, &["$defs", "scenario", "properties", "task", "enum"])?;
    let target_values = enum_values(&schema_json, &["$defs", "target", "properties", "evidence_kind", "enum"])?;

    let declared_products: BTreeSet<&str> = corpus.product_families.iter().map(String::as_str).collect();
    if declared_products.len() != corpus.product_families.len() || declared_products != product_values {
        global_errors.push("declared product_families do not exactly match schema enum".to_owned());
    }

    let mut ids = BTreeSet::new();
    let mut names = BTreeSet::new();
    let mut splits_by_group: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for scenario in &corpus.scenarios {
        if !ids.insert(scenario.scenario_id.as_str()) {
            global_errors.push(format!("duplicate scenario_id {}", scenario.scenario_id));
        }
        if !names.insert(scenario.name.as_str()) {
            global_errors.push(format!("duplicate scenario name {}", scenario.name));
        }
        if !product_values.contains(scenario.product_family.as_str()) {
            global_errors.push(format!("unknown product family in {}", scenario.scenario_id));
        }
        if !task_values.contains(scenario.task.as_str()) {
            global_errors.push(format!("unknown task in {}", scenario.scenario_id));
        }
        if !target_values.contains(scenario.target.evidence_kind.as_str()) {
            global_errors.push(format!("unknown target evidence kind in {}", scenario.scenario_id));
        }
        if !matches!(scenario.split.as_str(), "train" | "validation" | "test") {
            global_errors.push(format!("invalid split in {}", scenario.scenario_id));
        }
        splits_by_group
            .entry(scenario.group_id.as_str())
            .or_default()
            .insert(scenario.split.as_str());
    }

    if corpus.scenarios.len() < 8 {
        global_errors.push("synthetic corpus must contain at least eight scenarios".to_owned());
    }

    let mut scenario_results = Vec::new();
    let mut counts = BTreeMap::from([
        ("pass".to_owned(), 0usize),
        ("fail".to_owned(), 0usize),
        ("indeterminate".to_owned(), 0usize),
    ]);
    let mut mismatches = 0usize;

    for scenario in &corpus.scenarios {
        let group_leaked = splits_by_group
            .get(scenario.group_id.as_str())
            .is_some_and(|splits| splits.len() > 1);
        let (actual, reasons) = evaluate_scenario(scenario, group_leaked);
        *counts.get_mut(actual).expect("known disposition") += 1;
        let matches = actual == scenario.expected_disposition;
        if !matches {
            mismatches += 1;
        }
        scenario_results.push(json!({
            "scenario_id": scenario.scenario_id,
            "name": scenario.name,
            "split": scenario.split,
            "group_id": scenario.group_id,
            "target_id": scenario.target.target_id,
            "target_evidence_kind": scenario.target.evidence_kind,
            "actual_disposition": actual,
            "expected_disposition": scenario.expected_disposition,
            "expected_match": matches,
            "reasons": reasons
        }));
    }

    let status = if global_errors.is_empty() && mismatches == 0 {
        "pass"
    } else {
        "fail"
    };
    let receipt = json!({
        "tool": "beverage_benchmark_receipt",
        "version": "1.0.0",
        "status": status,
        "receipt_kind": "synthetic_contract_integrity_only",
        "corpus_id": corpus.corpus_id,
        "schema_version": corpus.schema_version,
        "source_class": corpus.evidence_class,
        "expected_head": expected_head,
        "actual_head": actual_head,
        "corpus_sha256": sha256_hex(&corpus_bytes),
        "schema_sha256": sha256_hex(&schema_bytes),
        "scenario_count": corpus.scenarios.len(),
        "counts": counts,
        "expected_disposition_mismatches": mismatches,
        "global_errors": global_errors,
        "scenario_results": scenario_results,
        "claim_limit": "A pass means the synthetic corpus, negative controls, strict data types and exact source head agree. It is not a beverage model result, sensory result, food-safety finding, provenance authentication or production qualification."
    });
    write_json(output_path, &receipt)?;
    if status == "pass" { Ok(0) } else { Ok(1) }
}

fn main() {
    match run() {
        Ok(code) => std::process::exit(code),
        Err(error) => {
            eprintln!("beverage benchmark receipt: {error}");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn scenario() -> Scenario {
        Scenario {
            scenario_id: "BEV-SYN-TEST".into(),
            name: "valid".into(),
            product_family: "beer".into(),
            task: "fermentation_trajectory_forecast".into(),
            split: "train".into(),
            group_id: "batch-1".into(),
            prediction_cutoff_hours: 12.0,
            measurements: vec![Measurement {
                feature_id: "density".into(),
                observed_at_hours: 12.0,
                value: 1.03,
                unit: "specific_gravity".into(),
                evidence_class: "synthetic_fixture".into(),
            }],
            target: Target {
                target_id: "residual_extract".into(),
                unit: "g_per_100g".into(),
                evidence_kind: "chemical_measurement".into(),
            },
            rights_status: "synthetic_only".into(),
            expected_disposition: "pass".into(),
        }
    }

    #[test]
    fn valid_cutoff_is_accepted() {
        let (actual, _) = evaluate_scenario(&scenario(), false);
        assert_eq!(actual, "pass");
    }

    #[test]
    fn post_cutoff_feature_is_rejected() {
        let mut value = scenario();
        value.measurements[0].observed_at_hours = 12.01;
        let (actual, _) = evaluate_scenario(&value, false);
        assert_eq!(actual, "fail");
    }

    #[test]
    fn unknown_rights_hold() {
        let mut value = scenario();
        value.rights_status = "unknown".into();
        let (actual, _) = evaluate_scenario(&value, false);
        assert_eq!(actual, "indeterminate");
    }

    #[test]
    fn reused_group_across_splits_is_rejected() {
        let (actual, _) = evaluate_scenario(&scenario(), true);
        assert_eq!(actual, "fail");
    }

    #[test]
    fn consumer_review_is_a_distinct_target_kind() {
        let mut value = scenario();
        value.target.evidence_kind = "public_review_rating".into();
        let (actual, _) = evaluate_scenario(&value, false);
        assert_eq!(actual, "pass");
        assert_ne!(value.target.evidence_kind, "blinded_expert_panel");
    }
}
