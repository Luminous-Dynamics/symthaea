// SPDX-License-Identifier: AGPL-3.0-or-later
//! Offline structural and integrity checks for Aero-commons evidence envelopes.
//!
//! This crate does not establish physical truth, engineering correctness,
//! authority, independence, airworthiness, or regulatory approval.

use codec_jcs::canonicalize_json_text;
use jsonschema::Validator;
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};

const DIALECT: &str = "https://json-schema.org/draft/2020-12/schema";
const PAYLOAD_DOMAIN: &[u8] = b"AERO-COMMONS-EVIDENCE-V0.1\0";

#[derive(Debug, Clone, Serialize)]
pub struct FixtureReport {
    pub fixture: String,
    pub expected_valid: bool,
    pub canonicalized: bool,
    pub canonical_sha256: Option<String>,
    pub actual_valid: bool,
    pub passed: bool,
    pub errors: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AuditReport {
    pub schema_dialect: String,
    pub schema_canonical_sha256: String,
    pub fixture_count: usize,
    pub passed_count: usize,
    pub all_passed: bool,
    pub fixtures: Vec<FixtureReport>,
}

/// Compile a self-contained Draft 2020-12 schema.
///
/// External references are rejected before compilation. The validator is also
/// configured offline, so schema evaluation cannot fetch network or file refs.
/// Draft 2020-12 `format` is asserted rather than treated as annotation-only.
pub fn compile_schema(schema_text: &str) -> Result<Validator, String> {
    let schema: Value = serde_json::from_str(schema_text)
        .map_err(|error| format!("schema JSON parse failed: {error}"))?;

    let dialect = schema
        .get("$schema")
        .and_then(Value::as_str)
        .ok_or_else(|| "schema must declare a string $schema dialect".to_owned())?;
    if dialect != DIALECT {
        return Err(format!(
            "unsupported schema dialect '{dialect}'; expected '{DIALECT}'"
        ));
    }

    reject_external_references(&schema, "$")?;

    jsonschema::options()
        .offline()
        .should_validate_formats(true)
        .build(&schema)
        .map_err(|error| format!("Draft 2020-12 schema compilation failed: {error}"))
}

fn reject_external_references(value: &Value, path: &str) -> Result<(), String> {
    match value {
        Value::Object(object) => {
            for key in ["$ref", "$dynamicRef", "$recursiveRef"] {
                if let Some(reference) = object.get(key) {
                    let reference = reference.as_str().ok_or_else(|| {
                        format!("{path}.{key} must be a string when present")
                    })?;
                    if !reference.starts_with('#') {
                        return Err(format!(
                            "external schema reference refused at {path}.{key}: {reference}"
                        ));
                    }
                }
            }
            for (key, child) in object {
                reject_external_references(child, &format!("{path}.{key}"))?;
            }
        }
        Value::Array(items) => {
            for (index, child) in items.iter().enumerate() {
                reject_external_references(child, &format!("{path}[{index}]"))?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// SHA-256 over exact artifact bytes. This is not an envelope digest.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut output = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        write!(&mut output, "{byte:02x}").expect("writing to String cannot fail");
    }
    output
}

/// Canonicalize untrusted JSON text using RFC 8785.
///
/// The selected implementation rejects duplicate member names, trailing data,
/// malformed Unicode, unsupported numeric representations, and integers
/// outside the interoperable I-JSON range.
pub fn canonical_json_bytes(raw_json: &str) -> Result<Vec<u8>, String> {
    canonicalize_json_text(raw_json)
        .map(String::into_bytes)
        .map_err(|error| format!("RFC 8785 canonicalization failed: {error}"))
}

/// SHA-256 over an arbitrary RFC 8785 canonical JSON document.
pub fn canonical_json_sha256(raw_json: &str) -> Result<String, String> {
    let canonical = canonical_json_bytes(raw_json)?;
    Ok(sha256_hex(&canonical))
}

/// SHA-256 over the domain-separated canonical payload of an evidence record.
///
/// The top-level integrity member is removed before canonicalization so the
/// digest and signature list cannot create a circular self-reference.
pub fn canonical_payload_sha256(raw_json: &str) -> Result<String, String> {
    // Validate raw input first: this rejects duplicate keys, trailing data,
    // malformed Unicode and non-I-JSON numeric representations.
    canonical_json_bytes(raw_json)?;

    let mut record: Value = serde_json::from_str(raw_json)
        .map_err(|error| format!("evidence record JSON parse failed: {error}"))?;
    let object = record
        .as_object_mut()
        .ok_or_else(|| "evidence record must be a JSON object".to_owned())?;
    object
        .remove("integrity")
        .ok_or_else(|| "evidence record is missing its integrity member".to_owned())?;

    let payload_json = serde_json::to_string(&record)
        .map_err(|error| format!("serialize evidence payload view: {error}"))?;
    let canonical_payload = canonical_json_bytes(&payload_json)?;

    let mut signing_input = Vec::with_capacity(PAYLOAD_DOMAIN.len() + canonical_payload.len());
    signing_input.extend_from_slice(PAYLOAD_DOMAIN);
    signing_input.extend_from_slice(&canonical_payload);
    Ok(sha256_hex(&signing_input))
}

/// Verify the stored SHA-256 payload digest. This does not verify signatures,
/// resolve authority keys, or establish the authority of the record issuer.
pub fn verify_payload_digest(raw_json: &str) -> Result<bool, String> {
    canonical_json_bytes(raw_json)?;
    let record: Value = serde_json::from_str(raw_json)
        .map_err(|error| format!("evidence record JSON parse failed: {error}"))?;
    let digest = record
        .pointer("/integrity/payload_digest")
        .ok_or_else(|| "record is missing integrity.payload_digest".to_owned())?;
    let algorithm = digest
        .get("algorithm")
        .and_then(Value::as_str)
        .ok_or_else(|| "payload digest algorithm is missing".to_owned())?;
    if algorithm != "sha-256" {
        return Err(format!("unsupported payload digest algorithm: {algorithm}"));
    }
    let expected = digest
        .get("value")
        .and_then(Value::as_str)
        .ok_or_else(|| "payload digest value is missing".to_owned())?;
    let actual = canonical_payload_sha256(raw_json)?;
    Ok(expected == actual)
}

fn semantic_issues(instance: &Value) -> Vec<String> {
    let mut issues = Vec::new();
    let record_kind = instance.get("record_kind").and_then(Value::as_str).unwrap_or("");
    let assertion = instance.get("assertion");
    let claim_level = assertion
        .and_then(|value| value.get("claim_level"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let claim_status = assertion
        .and_then(|value| value.get("status"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let verification_state = instance
        .get("verification")
        .and_then(|value| value.get("state"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let authority_type = instance
        .get("authority")
        .and_then(|value| value.get("authority_type"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let artifact_count = instance
        .get("artifacts")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);

    if claim_level == "regulatory_approval" && record_kind != "external_approval" {
        issues.push(
            "regulatory_approval claim level requires an external_approval record".to_owned(),
        );
    }

    if claim_status == "supported" {
        if verification_state != "verified" {
            issues.push(
                "supported assertion requires verification.state=verified".to_owned(),
            );
        }
        if artifact_count == 0 {
            issues.push("supported assertion requires at least one evidence artifact".to_owned());
        }
    }

    if record_kind == "external_approval" {
        if claim_level != "regulatory_approval" {
            issues.push(
                "external_approval record requires claim_level=regulatory_approval".to_owned(),
            );
        }
        if authority_type != "regulatory_authority" {
            issues.push(
                "external_approval record requires authority_type=regulatory_authority".to_owned(),
            );
        }
        if verification_state != "verified" {
            issues.push(
                "external_approval record requires verified approval-artifact integrity".to_owned(),
            );
        }
        if artifact_count == 0 {
            issues.push("external_approval record requires the original approval artifact".to_owned());
        }
    }

    issues
}

/// Validate a named fixture. Fixture names encode expected outcomes:
/// `evidence-record-positive-*.json` must validate and
/// `evidence-record-negative-*.json` must not validate.
pub fn audit_fixture(
    fixture_name: &str,
    raw_json: &str,
    validator: &Validator,
) -> FixtureReport {
    let expected_valid = if fixture_name == "evidence-record-positive.json"
        || fixture_name.starts_with("evidence-record-positive-")
    {
        true
    } else if fixture_name.starts_with("evidence-record-negative-") {
        false
    } else {
        return FixtureReport {
            fixture: fixture_name.to_owned(),
            expected_valid: false,
            canonicalized: false,
            canonical_sha256: None,
            actual_valid: false,
            passed: false,
            errors: vec![
                "fixture name must begin with evidence-record-positive or evidence-record-negative-"
                    .to_owned(),
            ],
        };
    };

    let canonical = match canonical_json_bytes(raw_json) {
        Ok(bytes) => Some(bytes),
        Err(error) => {
            return FixtureReport {
                fixture: fixture_name.to_owned(),
                expected_valid,
                canonicalized: false,
                canonical_sha256: None,
                actual_valid: false,
                passed: !expected_valid,
                errors: vec![error],
            };
        }
    };

    let instance: Value = match serde_json::from_str(raw_json) {
        Ok(instance) => instance,
        Err(error) => {
            return FixtureReport {
                fixture: fixture_name.to_owned(),
                expected_valid,
                canonicalized: true,
                canonical_sha256: canonical.as_deref().map(sha256_hex),
                actual_valid: false,
                passed: !expected_valid,
                errors: vec![format!("JSON parse failed after canonicalization: {error}")],
            };
        }
    };

    let mut errors = validator
        .iter_errors(&instance)
        .map(|error| format!("{}: {error}", error.instance_path()))
        .collect::<Vec<_>>();
    errors.extend(semantic_issues(&instance));
    let claim_status = instance
        .pointer("/assertion/status")
        .and_then(Value::as_str)
        .unwrap_or("");
    let record_kind = instance
        .get("record_kind")
        .and_then(Value::as_str)
        .unwrap_or("");
    if claim_status == "supported" || record_kind == "external_approval" {
        match verify_payload_digest(raw_json) {
            Ok(true) => {}
            Ok(false) => errors.push("integrity.payload_digest does not match the canonical payload".to_owned()),
            Err(error) => errors.push(error),
        }
    }
    let actual_valid = errors.is_empty();

    FixtureReport {
        fixture: fixture_name.to_owned(),
        expected_valid,
        canonicalized: true,
        canonical_sha256: canonical.as_deref().map(sha256_hex),
        actual_valid,
        passed: actual_valid == expected_valid,
        errors,
    }
}

/// Audit every JSON fixture in a directory in stable filename order.
pub fn audit_fixture_directory(
    schema_path: &Path,
    fixture_directory: &Path,
) -> Result<AuditReport, String> {
    let schema_text = fs::read_to_string(schema_path)
        .map_err(|error| format!("read schema {}: {error}", schema_path.display()))?;
    let validator = compile_schema(&schema_text)?;
    let schema_canonical_sha256 = canonical_json_sha256(&schema_text)?;

    let mut paths = Vec::<PathBuf>::new();
    for entry in fs::read_dir(fixture_directory).map_err(|error| {
        format!(
            "read fixture directory {}: {error}",
            fixture_directory.display()
        )
    })? {
        let entry = entry.map_err(|error| format!("read fixture directory entry: {error}"))?;
        let file_type = entry
            .file_type()
            .map_err(|error| format!("inspect fixture entry: {error}"))?;
        if file_type.is_file()
            && entry.path().extension().and_then(|extension| extension.to_str()) == Some("json")
        {
            paths.push(entry.path());
        }
    }
    paths.sort();

    if paths.is_empty() {
        return Err(format!(
            "no .json fixtures found in {}",
            fixture_directory.display()
        ));
    }

    let mut fixtures = Vec::with_capacity(paths.len());
    for path in paths {
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| format!("fixture path is not valid UTF-8: {}", path.display()))?;
        let raw_json = fs::read_to_string(&path)
            .map_err(|error| format!("read fixture {}: {error}", path.display()))?;
        fixtures.push(audit_fixture(name, &raw_json, &validator));
    }

    let passed_count = fixtures.iter().filter(|fixture| fixture.passed).count();
    Ok(AuditReport {
        schema_dialect: DIALECT.to_owned(),
        schema_canonical_sha256,
        fixture_count: fixtures.len(),
        passed_count,
        all_passed: passed_count == fixtures.len(),
        fixtures,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn schema_text() -> String {
        fs::read_to_string(
            repo_root().join("schemas/aero-commons/evidence-record-0.1.schema.json"),
        )
        .expect("Aero-commons schema fixture must be present")
    }

    #[test]
    fn sha256_matches_known_answer_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn jcs_matches_rfc_8785_section_3_example() {
        let input = r#"{"numbers":[333333333.33333329,1E30,4.50,2e-3,0.000000000000000000000000001],"string":"\u20ac$\u000F\u000aA'\u0042\u0022\u005c\\\"\/","literals":[null,true,false]}"#;
        let expected = r#"{"literals":[null,true,false],"numbers":[333333333.3333333,1e+30,4.5,0.002,1e-27],"string":"€$\u000f\nA'B\"\\\\\"/"}"#;
        let actual = canonicalize_json_text(input).expect("RFC example must canonicalize");
        assert_eq!(actual, expected);
    }

    #[test]
    fn jcs_orders_property_names_by_utf16_code_units() {
        let input = r#"{"\u20ac":"Euro Sign","\r":"Carriage Return","\ufb33":"Hebrew Letter Dalet With Dagesh","1":"One","\ud83d\ude00":"Emoji: Grinning Face","\u0080":"Control","\u00f6":"Latin Small Letter O With Diaeresis"}"#;
        let actual = canonicalize_json_text(input).expect("RFC sorting example must canonicalize");
        let labels = [
            "Carriage Return",
            "One",
            "Control",
            "Latin Small Letter O With Diaeresis",
            "Euro Sign",
            "Emoji: Grinning Face",
            "Hebrew Letter Dalet With Dagesh",
        ];
        let positions = labels
            .iter()
            .map(|label| actual.find(label).expect("label remains in JSON"))
            .collect::<Vec<_>>();
        assert!(positions.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn jcs_rejects_duplicate_keys_and_trailing_data() {
        assert!(canonicalize_json_text(r#"{"id":"A","id":"B"}"#).is_err());
        assert!(canonicalize_json_text(r#"{"id":"A"} true"#).is_err());
    }

    #[test]
    fn jcs_rejects_integer_tokens_outside_i_json_safe_range() {
        assert!(canonicalize_json_text("9007199254740992").is_err());
        assert_eq!(canonicalize_json_text("-0").unwrap(), "0");
    }

    #[test]
    fn payload_digest_excludes_integrity_and_binds_the_record() {
        let path = repo_root()
            .join("schemas/aero-commons/fixtures/evidence-record-positive.json");
        let raw = fs::read_to_string(path).expect("positive fixture");
        let mut record: Value = serde_json::from_str(&raw).expect("fixture JSON");

        let digest = canonical_payload_sha256(&raw).expect("payload digest");
        record["integrity"]["payload_digest"]["value"] = Value::String(digest);
        let with_digest = serde_json::to_string(&record).expect("serialize record");
        assert!(verify_payload_digest(&with_digest).expect("verify payload digest"));

        record["integrity"]["signatures"] = serde_json::json!([{
            "algorithm": "test-only-placeholder",
            "key_id": "test-key",
            "signed_at": "2026-12-20T00:00:00Z",
            "signature_value": "not-a-real-signature"
        }]);
        let with_signature_metadata =
            serde_json::to_string(&record).expect("serialize record with signature metadata");
        assert!(verify_payload_digest(&with_signature_metadata)
            .expect("integrity metadata is excluded from payload"));

        record["assertion"]["statement"] =
            Value::String("tampered statement".to_owned());
        let tampered = serde_json::to_string(&record).expect("serialize tampered record");
        assert!(!verify_payload_digest(&tampered).expect("compute tampered payload"));
    }

    #[test]
    fn supported_claim_requires_a_matching_payload_digest() {
        let validator = compile_schema(&schema_text()).expect("schema compiles");
        let path = repo_root()
            .join("schemas/aero-commons/fixtures/evidence-record-positive.json");
        let raw = fs::read_to_string(path).expect("positive fixture");
        let mut instance: Value = serde_json::from_str(&raw).expect("fixture JSON");
        instance["assertion"]["status"] = Value::String("supported".to_owned());
        instance["verification"]["state"] = Value::String("verified".to_owned());

        let before_digest = serde_json::to_string(&instance).expect("serialize without new digest");
        let digest = canonical_payload_sha256(&before_digest).expect("payload digest");
        instance["integrity"]["payload_digest"]["value"] = Value::String(digest);
        let complete = serde_json::to_string(&instance).expect("serialize complete record");
        let report = audit_fixture(
            "evidence-record-positive-supported-payload-digest.json",
            &complete,
            &validator,
        );
        assert!(report.passed, "{:#?}", report);
        assert!(report.actual_valid);
    }

    #[test]
    fn schema_compiles_offline_and_rejects_external_references() {
        let schema = schema_text();
        compile_schema(&schema).expect("Aero-commons schema should compile offline");

        let external = r#"{"$schema":"https://json-schema.org/draft/2020-12/schema","$ref":"https://example.invalid/schema.json"}"#;
        assert!(compile_schema(external).is_err());
    }

    #[test]
    fn positive_and_negative_fixtures_match_their_expectations() {
        let schema_path =
            repo_root().join("schemas/aero-commons/evidence-record-0.1.schema.json");
        let fixtures = repo_root().join("schemas/aero-commons/fixtures");
        let report = audit_fixture_directory(&schema_path, &fixtures).expect("fixtures audit");
        assert!(report.all_passed, "{:#?}", report.fixtures);
        assert!(report.fixture_count >= 3);
    }

    #[test]
    fn semantic_gate_prevents_claim_level_promotion() {
        let validator = compile_schema(&schema_text()).expect("schema compiles");
        let path = repo_root()
            .join("schemas/aero-commons/fixtures/evidence-record-positive.json");
        let raw = fs::read_to_string(path).expect("positive fixture");
        let mut instance: Value = serde_json::from_str(&raw).expect("fixture JSON");
        instance["assertion"]["claim_level"] = Value::String("regulatory_approval".to_owned());
        let mutated = serde_json::to_string(&instance).expect("serialize mutated fixture");
        let report = audit_fixture(
            "evidence-record-negative-regulatory-claim-promotion.json",
            &mutated,
            &validator,
        );
        assert!(report.passed, "{:#?}", report);
        assert!(!report.actual_valid);
        assert!(report.errors.iter().any(|error| error.contains("requires an external_approval")));
    }

    #[test]
    fn supported_claim_requires_verified_evidence() {
        let validator = compile_schema(&schema_text()).expect("schema compiles");
        let path = repo_root()
            .join("schemas/aero-commons/fixtures/evidence-record-positive.json");
        let raw = fs::read_to_string(path).expect("positive fixture");
        let mut instance: Value = serde_json::from_str(&raw).expect("fixture JSON");
        instance["assertion"]["status"] = Value::String("supported".to_owned());
        let mutated = serde_json::to_string(&instance).expect("serialize mutated fixture");
        let report = audit_fixture(
            "evidence-record-negative-supported-without-verification.json",
            &mutated,
            &validator,
        );
        assert!(report.passed, "{:#?}", report);
        assert!(!report.actual_valid);
        assert!(report.errors.iter().any(|error| error.contains("verification.state=verified")));
    }

    #[test]
    fn format_date_time_is_an_assertion() {
        let schema = schema_text();
        let validator = compile_schema(&schema).expect("schema compiles");
        let path = repo_root()
            .join("schemas/aero-commons/fixtures/evidence-record-positive.json");
        let raw = fs::read_to_string(path).expect("positive fixture");
        let invalid_time = raw.replace(
            "2026-12-20T00:00:00Z",
            "not-a-date-time",
        );
        let report = audit_fixture(
            "evidence-record-negative-invalid-date-time.json",
            &invalid_time,
            &validator,
        );
        assert!(report.passed, "{:#?}", report);
        assert!(!report.actual_valid);
    }
}
