// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Independent JSON Schema Draft 2020-12 audit for a local schema/instance pair.
//! External reference resolution is prohibited: this tool performs no network or
//! arbitrary filesystem schema retrieval.

use beverage_benchmark_harness::{parse_flags, read_json, reject_unknown_flags, required_flag, sha256_hex, write_json};
use jsonschema::validator_for;
use serde_json::{json, Value};

const DRAFT: &str = "https://json-schema.org/draft/2020-12/schema";

fn reject_external_refs(value: &Value, location: &str, errors: &mut Vec<String>) {
    match value {
        Value::Object(map) => {
            for (key, child) in map {
                if matches!(key.as_str(), "$ref" | "$dynamicRef" | "$recursiveRef") {
                    match child.as_str() {
                        Some(reference) if reference.starts_with('#') => {}
                        Some(reference) => errors.push(format!(
                            "{location}.{key}: external reference {reference:?} is prohibited"
                        )),
                        None => errors.push(format!("{location}.{key}: reference must be a string")),
                    }
                }
                reject_external_refs(child, &format!("{location}.{key}"), errors);
            }
        }
        Value::Array(items) => {
            for (index, child) in items.iter().enumerate() {
                reject_external_refs(child, &format!("{location}[{index}]"), errors);
            }
        }
        _ => {}
    }
}

fn run() -> Result<i32, String> {
    let flags = parse_flags(std::env::args().skip(1))?;
    reject_unknown_flags(&flags, &["schema", "instance", "out"])?;
    let schema_path = required_flag(&flags, "schema")?;
    let instance_path = required_flag(&flags, "instance")?;
    let output_path = required_flag(&flags, "out")?;

    let (schema_bytes, schema) = read_json(schema_path)?;
    let (instance_bytes, instance) = read_json(instance_path)?;
    let mut errors = Vec::new();

    if schema.get("$schema").and_then(Value::as_str) != Some(DRAFT) {
        errors.push("schema must declare JSON Schema Draft 2020-12".to_owned());
    }
    reject_external_refs(&schema, "$", &mut errors);

    let mut validation_errors = Vec::new();
    if errors.is_empty() {
        match validator_for(&schema) {
            Ok(validator) => {
                for error in validator.iter_errors(&instance) {
                    validation_errors.push(error.to_string());
                }
            }
            Err(error) => errors.push(format!("schema compilation/meta-schema validation failed: {error}")),
        }
    }

    let status = if errors.is_empty() && validation_errors.is_empty() {
        "pass"
    } else {
        "fail"
    };
    let receipt = json!({
        "tool": "schema_contract_audit",
        "version": "1.0.0",
        "status": status,
        "dialect": DRAFT,
        "schema_path": schema_path,
        "instance_path": instance_path,
        "schema_sha256": sha256_hex(&schema_bytes),
        "instance_sha256": sha256_hex(&instance_bytes),
        "external_reference_policy": "local_fragment_references_only",
        "structural_errors": errors,
        "instance_validation_errors": validation_errors,
        "claim_limit": "A pass means this local instance validates against the local schema using the pinned Rust validator. It does not prove the schema captures every scientific invariant or that the underlying scenario is true."
    });
    write_json(output_path, &receipt)?;
    if status == "pass" { Ok(0) } else { Ok(1) }
}

fn main() {
    match run() {
        Ok(code) => std::process::exit(code),
        Err(error) => {
            eprintln!("schema contract audit: {error}");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_json_pointer_refs_are_allowed() {
        let schema = serde_json::json!({"$ref": "#/$defs/value", "$defs": {"value": {"type": "string"}}});
        let mut errors = Vec::new();
        reject_external_refs(&schema, "$", &mut errors);
        assert!(errors.is_empty());
    }

    #[test]
    fn network_and_file_refs_are_rejected() {
        for reference in ["https://example.invalid/schema.json", "file:///tmp/schema.json"] {
            let schema = serde_json::json!({"$ref": reference});
            let mut errors = Vec::new();
            reject_external_refs(&schema, "$", &mut errors);
            assert_eq!(errors.len(), 1);
        }
    }

    #[test]
    fn nested_external_refs_are_rejected() {
        let schema = serde_json::json!({
            "properties": {
                "nested": {"$dynamicRef": "https://example.invalid/dynamic.json"}
            }
        });
        let mut errors = Vec::new();
        reject_external_refs(&schema, "$", &mut errors);
        assert_eq!(errors.len(), 1);
    }

    #[test]
    fn local_draft_2020_schema_compiles_and_validates() {
        let schema = serde_json::json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "required": ["value"],
            "properties": {"value": {"type": "integer"}},
            "additionalProperties": false
        });
        let validator = validator_for(&schema).expect("valid draft 2020-12 schema");
        assert!(validator.validate(&serde_json::json!({"value": 3})).is_ok());
        assert!(validator.validate(&serde_json::json!({"value": "three"})).is_err());
    }
}
