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
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

const DIALECT: &str = "https://json-schema.org/draft/2020-12/schema";
const PAYLOAD_DOMAIN: &[u8] = b"AERO-COMMONS-EVIDENCE-V0.1\0";

#[derive(Debug, Clone, Serialize)]
pub struct FixtureReport {
    pub fixture: String,
    pub expected_valid: bool,
    pub canonicalized: bool,
    pub input_canonical_sha256: Option<String>,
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

#[derive(Debug, Clone, Serialize)]
pub struct DependencyIssue {
    pub record_id: String,
    pub dependency_id: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct BundleReport {
    pub record_count: usize,
    pub individually_valid_count: usize,
    pub dependency_issue_count: usize,
    pub artifact_issue_count: usize,
    pub all_passed: bool,
    pub records: Vec<FixtureReport>,
    pub dependency_issues: Vec<DependencyIssue>,
    pub artifact_issues: Vec<DependencyIssue>,
}

#[derive(Debug, Clone)]
struct BundleNode {
    payload_digest: String,
    record_kind: String,
    verification_state: String,
    claim_status: Option<String>,
    dependencies: Vec<(String, String)>,
}

/// Load a directory of positive-named records and validate the bundle graph.
///
/// The bundle must contain its referenced artifacts under a content-addressed
/// offline store rooted at `artifacts/sha256/`.
pub fn audit_bundle_directory(
    schema_path: &Path,
    bundle_directory: &Path,
) -> Result<BundleReport, String> {
    let schema_text = fs::read_to_string(schema_path)
        .map_err(|error| format!("read schema {}: {error}", schema_path.display()))?;
    let validator = compile_schema(&schema_text)?;

    let mut paths = Vec::<PathBuf>::new();
    for entry in fs::read_dir(bundle_directory).map_err(|error| {
        format!(
            "read bundle directory {}: {error}",
            bundle_directory.display()
        )
    })? {
        let entry = entry.map_err(|error| format!("read bundle entry: {error}"))?;
        let file_type = entry
            .file_type()
            .map_err(|error| format!("inspect bundle entry: {error}"))?;
        if file_type.is_file()
            && entry.path().extension().and_then(|extension| extension.to_str()) == Some("json")
        {
            paths.push(entry.path());
        }
    }
    paths.sort();
    if paths.is_empty() {
        return Err(format!(
            "no .json records found in bundle directory {}",
            bundle_directory.display()
        ));
    }

    let mut records = Vec::with_capacity(paths.len());
    for path in paths {
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| format!("bundle file name is not valid UTF-8: {}", path.display()))?;
        if !name.starts_with("evidence-record-positive") {
            return Err(format!(
                "bundle directory accepts only positive-named records; found '{name}'"
            ));
        }
        let raw_json = fs::read_to_string(&path)
            .map_err(|error| format!("read bundle record {}: {error}", path.display()))?;
        records.push((name.to_owned(), raw_json));
    }
    let root = bundle_directory
        .canonicalize()
        .map_err(|error| format!("resolve bundle root {}: {error}", bundle_directory.display()))?;
    let mut report = audit_record_bundle(&records, &validator);
    report.artifact_issues = verify_bundle_artifacts(&root, &records);
    report.artifact_issue_count = report.artifact_issues.len();
    report.all_passed &= report.artifact_issue_count == 0;
    Ok(report)
}

fn verify_bundle_artifacts(
    bundle_root: &Path,
    records: &[(String, String)],
) -> Vec<DependencyIssue> {
    let mut issues = Vec::new();
    for (record_name, raw_json) in records {
        let record: Value = match serde_json::from_str(raw_json) {
            Ok(value) => value,
            Err(error) => {
                issues.push(DependencyIssue {
                    record_id: record_name.clone(),
                    dependency_id: String::new(),
                    reason: format!("cannot parse record while checking artifacts: {error}"),
                });
                continue;
            }
        };
        let record_id = record
            .get("record_id")
            .and_then(Value::as_str)
            .unwrap_or(record_name);
        let Some(artifacts) = record.get("artifacts").and_then(Value::as_array) else {
            continue;
        };
        for artifact in artifacts {
            let artifact_id = artifact
                .get("artifact_id")
                .and_then(Value::as_str)
                .unwrap_or("<unknown-artifact>");
            if let Err(reason) = verify_bundle_artifact_reference(bundle_root, artifact) {
                issues.push(DependencyIssue {
                    record_id: record_id.to_owned(),
                    dependency_id: artifact_id.to_owned(),
                    reason,
                });
            }
        }
    }
    issues
}

/// Validate one offline content-addressed artifact. The only accepted URI form
/// is artifact://sha256/<lowercase-hex-digest>, stored at
/// artifacts/sha256/<digest> beneath the bundle root. Symlinks are refused.
fn verify_bundle_artifact_reference(
    bundle_root: &Path,
    artifact: &Value,
) -> Result<(), String> {
    let artifact_id = artifact
        .get("artifact_id")
        .and_then(Value::as_str)
        .unwrap_or("<unknown-artifact>");
    let uri = artifact
        .get("uri")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{artifact_id}: artifact URI is missing"))?;
    let digest = artifact
        .pointer("/content_digest/value")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{artifact_id}: artifact content digest is missing"))?;
    let algorithm = artifact
        .pointer("/content_digest/algorithm")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{artifact_id}: artifact digest algorithm is missing"))?;
    if algorithm != "sha-256" {
        return Err(format!(
            "{artifact_id}: unsupported artifact digest algorithm '{algorithm}'"
        ));
    }
    if digest.len() != 64
        || !digest.bytes().all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(format!("{artifact_id}: artifact digest is not lowercase SHA-256 hex"));
    }
    let expected_uri = format!("artifact://sha256/{digest}");
    if uri != expected_uri {
        return Err(format!(
            "{artifact_id}: offline artifact URI must exactly equal '{expected_uri}'"
        ));
    }
    let expected_size = artifact
        .get("size_bytes")
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("{artifact_id}: artifact size_bytes is missing or invalid"))?;

    let artifacts_dir = bundle_root.join("artifacts");
    let digest_dir = artifacts_dir.join("sha256");
    for directory in [&artifacts_dir, &digest_dir] {
        let metadata = std::fs::symlink_metadata(directory).map_err(|error| {
            format!(
                "{artifact_id}: artifact store directory '{}' is unavailable: {error}",
                directory.display()
            )
        })?;
        if metadata.file_type().is_symlink() || !metadata.is_dir() {
            return Err(format!(
                "{artifact_id}: artifact store path '{}' must be a real directory, not a symlink",
                directory.display()
            ));
        }
    }

    let artifact_path = digest_dir.join(digest);
    let metadata = std::fs::symlink_metadata(&artifact_path).map_err(|error| {
        format!(
            "{artifact_id}: content-addressed artifact '{}' is unavailable: {error}",
            artifact_path.display()
        )
    })?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(format!(
            "{artifact_id}: content-addressed artifact must be a regular file, not a symlink"
        ));
    }
    let canonical_path = artifact_path
        .canonicalize()
        .map_err(|error| format!("{artifact_id}: resolve artifact path: {error}"))?;
    if !canonical_path.starts_with(bundle_root) {
        return Err(format!("{artifact_id}: artifact path escapes the bundle root"));
    }

    let bytes = fs::read(&canonical_path)
        .map_err(|error| format!("{artifact_id}: read artifact bytes: {error}"))?;
    if bytes.len() as u64 != expected_size {
        return Err(format!(
            "{artifact_id}: artifact size mismatch (expected {expected_size}, got {})",
            bytes.len()
        ));
    }
    let actual_digest = sha256_hex(&bytes);
    if actual_digest != digest {
        return Err(format!(
            "{artifact_id}: artifact bytes SHA-256 mismatch (expected {digest}, got {actual_digest})"
        ));
    }
    Ok(())
}

/// Validate a set of positive-named records as one evidence bundle.
///
/// Supported claims require every declared dependency to be present, to match
/// the referenced record's domain-separated canonical payload digest, and to
/// have verified evidence. v0.1 only accepts SUPPORTED at research claim level;
/// it does not authenticate signer keys or external regulatory authority.
pub fn audit_record_bundle(
    records: &[(String, String)],
    validator: &Validator,
) -> BundleReport {
    let mut record_reports = Vec::with_capacity(records.len());
    let mut dependency_issues = Vec::new();
    let mut nodes = BTreeMap::<String, BundleNode>::new();

    for (fixture_name, raw_json) in records {
        let report = audit_fixture(fixture_name, raw_json, validator);
        record_reports.push(report);

        let instance: Value = match serde_json::from_str(raw_json) {
            Ok(value) => value,
            Err(_) => continue,
        };
        let record_id = instance
            .get("record_id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        if record_id.is_empty() {
            dependency_issues.push(DependencyIssue {
                record_id: fixture_name.clone(),
                dependency_id: String::new(),
                reason: "record_id is required for bundle indexing".to_owned(),
            });
            continue;
        }
        if nodes.contains_key(&record_id) {
            dependency_issues.push(DependencyIssue {
                record_id: record_id.clone(),
                dependency_id: String::new(),
                reason: "duplicate record_id in bundle".to_owned(),
            });
            continue;
        }

        let payload_digest = match canonical_payload_sha256(raw_json) {
            Ok(digest) => digest,
            Err(error) => {
                dependency_issues.push(DependencyIssue {
                    record_id: record_id.clone(),
                    dependency_id: String::new(),
                    reason: format!("cannot compute canonical payload digest: {error}"),
                });
                continue;
            }
        };
        let record_kind = instance
            .get("record_kind")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let verification_state = instance
            .pointer("/verification/state")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let claim_status = instance
            .pointer("/assertion/status")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let dependencies = instance
            .get("dependencies")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| {
                        let target = item.get("record_id")?.as_str()?.to_owned();
                        let digest = item.get("required_digest")?.as_str()?.to_owned();
                        Some((target, digest))
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();

        nodes.insert(
            record_id,
            BundleNode {
                payload_digest,
                record_kind,
                verification_state,
                claim_status,
                dependencies,
            },
        );
    }

    // Dependencies of supported claims are mandatory. Missing evidence,
    // identity mismatch, stale content, or unverified upstream records fail closed.
    let mut graph = BTreeMap::<String, Vec<String>>::new();
    for (record_id, node) in &nodes {
        graph.entry(record_id.clone()).or_default();
        let requires_dependencies = node.claim_status.as_deref() == Some("supported")
            || node.verification_state == "verified"
            || node.record_kind == "external_approval";
        if !requires_dependencies {
            continue;
        }

        let mut seen_dependencies = BTreeSet::new();
        for (dependency_id, required_digest) in &node.dependencies {
            if !seen_dependencies.insert(dependency_id.clone()) {
                dependency_issues.push(DependencyIssue {
                    record_id: record_id.clone(),
                    dependency_id: dependency_id.clone(),
                    reason: "duplicate dependency edge".to_owned(),
                });
                continue;
            }
            let Some(target) = nodes.get(dependency_id) else {
                dependency_issues.push(DependencyIssue {
                    record_id: record_id.clone(),
                    dependency_id: dependency_id.clone(),
                    reason: "required dependency is absent from the supplied bundle".to_owned(),
                });
                continue;
            };

            graph
                .entry(record_id.clone())
                .or_default()
                .push(dependency_id.clone());

            let expected_digest = format!("sha256:{}", target.payload_digest);
            if required_digest != &expected_digest {
                dependency_issues.push(DependencyIssue {
                    record_id: record_id.clone(),
                    dependency_id: dependency_id.clone(),
                    reason: "required_digest does not match the referenced canonical payload digest"
                        .to_owned(),
                });
            }
            if target.verification_state != "verified" {
                dependency_issues.push(DependencyIssue {
                    record_id: record_id.clone(),
                    dependency_id: dependency_id.clone(),
                    reason: format!(
                        "required dependency verification state is '{}', not 'verified'",
                        target.verification_state
                    ),
                });
            }
            if target
                .claim_status
                .as_deref()
                .is_some_and(|status| status != "supported")
            {
                dependency_issues.push(DependencyIssue {
                    record_id: record_id.clone(),
                    dependency_id: dependency_id.clone(),
                    reason: "referenced claim is not supported".to_owned(),
                });
            }
        }
    }

    // Kahn topological pass: cyclic mandatory dependencies are never a valid
    // proof chain, even if each individual JSON record is well-formed.
    let mut indegree = nodes
        .keys()
        .map(|record_id| (record_id.clone(), 0usize))
        .collect::<BTreeMap<_, _>>();
    for targets in graph.values() {
        for target in targets {
            if let Some(degree) = indegree.get_mut(target) {
                *degree = degree.saturating_add(1);
            }
        }
    }
    let mut queue = indegree
        .iter()
        .filter_map(|(record_id, degree)| (*degree == 0).then_some(record_id.clone()))
        .collect::<VecDeque<_>>();
    let mut visited = 0usize;
    while let Some(record_id) = queue.pop_front() {
        visited += 1;
        if let Some(targets) = graph.get(&record_id) {
            for target in targets {
                if let Some(degree) = indegree.get_mut(target) {
                    *degree = degree.saturating_sub(1);
                    if *degree == 0 {
                        queue.push_back(target.clone());
                    }
                }
            }
        }
    }
    if visited != nodes.len() {
        dependency_issues.push(DependencyIssue {
            record_id: "<bundle>".to_owned(),
            dependency_id: "<cycle>".to_owned(),
            reason: "dependency graph contains a cycle".to_owned(),
        });
    }

    let individually_valid_count = record_reports.iter().filter(|report| report.passed).count();
    let dependency_issue_count = dependency_issues.len();
    let all_passed =
        !records.is_empty() && individually_valid_count == records.len() && dependency_issue_count == 0;

    BundleReport {
        record_count: records.len(),
        individually_valid_count,
        dependency_issue_count,
        artifact_issue_count: 0,
        all_passed,
        records: record_reports,
        dependency_issues,
        artifact_issues: Vec::new(),
    }
}

fn write_synthetic_demo_record(
    bundle_root: &Path,
    slug: &str,
    record_kind: &str,
    entity_kind: &str,
    entity_id: &str,
    configuration_digest: Option<&str>,
    statement: &str,
    dependencies: Vec<(String, String, String)>,
    evidence_kind: &str,
    evidence_data: Value,
    extensions: Value,
) -> Result<String, String> {
    let record_id = format!("urn:aero-commons:demo:component-lifecycle:v0.1:{slug}");
    let artifact_id = format!("{record_id}:artifact");
    let artifact_payload = serde_json::json!({
        "artifact_schema": "aero-commons-synthetic-artifact/0.1",
        "artifact_id": artifact_id,
        "record_id": record_id,
        "evidence_kind": evidence_kind,
        "synthetic": true,
        "claim_ceiling": "research_only",
        "not_physical_measurement_or_approval": true,
        "data": evidence_data
    });
    let mut artifact_bytes = serde_json::to_vec_pretty(&artifact_payload)
        .map_err(|error| format!("serialize synthetic artifact {slug}: {error}"))?;
    artifact_bytes.push(b'\n');
    let artifact_digest = sha256_hex(&artifact_bytes);
    let artifact_dir = bundle_root.join("artifacts").join("sha256");
    fs::create_dir_all(&artifact_dir)
        .map_err(|error| format!("create synthetic artifact store: {error}"))?;
    fs::write(artifact_dir.join(&artifact_digest), &artifact_bytes)
        .map_err(|error| format!("write synthetic artifact {slug}: {error}"))?;

    let dependency_values = dependencies
        .into_iter()
        .map(|(dependency_id, digest, relationship)| {
            serde_json::json!({
                "record_id": dependency_id,
                "required_digest": format!("sha256:{digest}"),
                "relationship": relationship
            })
        })
        .collect::<Vec<_>>();

    let mut subject = serde_json::json!({
        "entity_kind": entity_kind,
        "entity_id": entity_id
    });
    if let Some(configuration_digest) = configuration_digest {
        subject["configuration_digest"] = Value::String(configuration_digest.to_owned());
    }

    let mut record = serde_json::json!({
        "schema": "aero-commons/evidence/0.1",
        "record_id": record_id,
        "record_kind": record_kind,
        "created_at": "2026-12-20T10:00:00Z",
        "issuer": {
            "actor_id": "did:example:aero-commons-demo-author",
            "organisation_id": "org:luminous-dynamics-demo",
            "role": "synthetic_demo_author"
        },
        "subject": subject,
        "assertion": {
            "claim_id": format!("{record_id}:claim"),
            "statement": statement,
            "status": "supported",
            "claim_level": "research",
            "applicability": {
                "operating_domain": "synthetic_component_lifecycle_v0.1",
                "exclusions": [
                    "All records and observations are generated synthetic fixtures.",
                    "No physical component, aircraft, manufacturing operation, inspection, maintenance action, or release is represented.",
                    "This record does not establish airworthiness, certification, production qualification, or return-to-service authority."
                ]
            }
        },
        "artifacts": [{
            "artifact_id": artifact_id,
            "media_type": "application/json",
            "uri": format!("artifact://sha256/{artifact_digest}"),
            "content_digest": {
                "algorithm": "sha-256",
                "value": artifact_digest
            },
            "size_bytes": artifact_bytes.len()
        }],
        "dependencies": dependency_values,
        "provenance": {
            "source_system": "aero-commons-synthetic-demo",
            "source_revision": "component-lifecycle/v0.1",
            "tool_name": "aero-commons-evidence-demo-generator",
            "tool_version": "0.1.0",
            "environment_digest": null,
            "input_manifest_digest": null
        },
        "verification": {
            "state": "verified",
            "method": "synthetic_fixture_integrity_and_graph_contract_checks_only",
            "verifier_actor_id": "aero-commons-evidence-demo-validator",
            "independence_record_id": null,
            "review_artifact_id": artifact_id
        },
        "authority": {
            "authority_type": "internal_engineering",
            "authority_id": "org:luminous-dynamics-demo",
            "scope": "synthetic_demo_only_not_physical_engineering_or_regulatory_authority",
            "delegation_record_id": null
        },
        "validity": {
            "valid_from": "2026-12-20T10:00:00Z",
            "valid_until": null,
            "review_due": null,
            "invalidation_triggers": [
                "any_dependency_payload_digest_changed",
                "any_artifact_bytes_changed",
                "configuration_identity_changed",
                "synthetic_fixture_schema_changed"
            ]
        },
        "relationships": {
            "supersedes": [],
            "derived_from": [],
            "contradicts": [],
            "related_records": []
        },
        "integrity": {
            "canonicalization": "RFC8785",
            "payload_digest": {
                "algorithm": "sha-256",
                "value": "0".repeat(64)
            },
            "signatures": []
        },
        "extensions": extensions
    });

    let provisional = serde_json::to_string(&record)
        .map_err(|error| format!("serialize provisional synthetic record {slug}: {error}"))?;
    let payload_digest = canonical_payload_sha256(&provisional)?;
    record["integrity"]["payload_digest"]["value"] = Value::String(payload_digest.clone());

    let mut record_bytes = serde_json::to_vec_pretty(&record)
        .map_err(|error| format!("serialize synthetic record {slug}: {error}"))?;
    record_bytes.push(b'\n');
    let record_dir = bundle_root;
    fs::write(
        record_dir.join(format!("evidence-record-positive-{slug}.json")),
        record_bytes,
    )
    .map_err(|error| format!("write synthetic record {slug}: {error}"))?;

    Ok(payload_digest)
}

/// Write and audit a deterministic, wholly synthetic component lifecycle bundle.
///
/// The demo covers definition, material lot, manufacturing, calibration,
/// measurement, independent inspection, acceptance, installation, maintenance
/// task/work order, functional test, and a research-level return-to-service
/// evidence completeness claim. No physical or regulatory authority is implied.
pub fn write_synthetic_component_lifecycle_demo(
    bundle_directory: &Path,
    schema_path: &Path,
) -> Result<BundleReport, String> {
    if bundle_directory.exists() {
        return Err(format!(
            "refusing to overwrite existing synthetic demo directory: {}",
            bundle_directory.display()
        ));
    }
    fs::create_dir_all(bundle_directory)
        .map_err(|error| format!("create synthetic demo bundle directory: {error}"))?;

    let aircraft_config_digest = sha256_hex(b"synthetic-airframe-config-v0.1");
    let part_config_digest = sha256_hex(b"synthetic-bracket-design-rev-a-v0.1");

    let aircraft_config = write_synthetic_demo_record(
        bundle_directory,
        "aircraft-config-baseline",
        "configuration_snapshot",
        "aircraft_type",
        "SYNTHETIC-TRAINER-001:CONFIG-A",
        Some(&aircraft_config_digest),
        "The declared synthetic aircraft configuration baseline is present for the lifecycle demonstration.",
        vec![],
        "aircraft_configuration_baseline",
        serde_json::json!({
            "aircraft_type": "SYNTHETIC-TRAINER-001",
            "configuration_revision": "CONFIG-A",
            "installed_positions": ["FWD-EQUIPMENT-BRACKET"],
            "synthetic": true
        }),
        serde_json::json!({"configuration_revision":"CONFIG-A"}),
    )?;

    let part_design = write_synthetic_demo_record(
        bundle_directory,
        "part-design-baseline",
        "configuration_snapshot",
        "part_definition",
        "SIM-BRACKET-001:REV-A",
        Some(&part_config_digest),
        "The synthetic component design definition and declared revision are present.",
        vec![],
        "part_design_baseline",
        serde_json::json!({
            "part_number": "SIM-BRACKET-001",
            "revision": "A",
            "drawing_id": "SIM-DWG-001",
            "units": "mm",
            "design_state": "synthetic_baseline"
        }),
        serde_json::json!({"part_number":"SIM-BRACKET-001","revision":"A"}),
    )?;

    let material_spec = write_synthetic_demo_record(
        bundle_directory,
        "material-specification",
        "requirement",
        "material_specification",
        "DEMO-ALLOY-A:SPEC-REV-A",
        Some(&part_config_digest),
        "The synthetic material specification required by the component definition is present.",
        vec![(format!("urn:aero-commons:demo:component-lifecycle:v0.1:part-design-baseline"), part_design.clone(), "derived_from".to_owned())],
        "material_specification",
        serde_json::json!({
            "material_code": "DEMO-ALLOY-A",
            "specification_revision": "A",
            "temper": "DEMO-T1",
            "allowables_status": "synthetic_not_for_design"
        }),
        serde_json::json!({"material_code":"DEMO-ALLOY-A"}),
    )?;

    let material_lot = write_synthetic_demo_record(
        bundle_directory,
        "material-lot-receipt",
        "material_batch",
        "material_batch",
        "LOT-DEMO-001",
        Some(&part_config_digest),
        "The synthetic material lot is linked to the required material specification.",
        vec![(format!("urn:aero-commons:demo:component-lifecycle:v0.1:material-specification"), material_spec.clone(), "uses_input".to_owned())],
        "material_lot_receipt",
        serde_json::json!({
            "supplier_id": "SUPPLIER-DEMO-01",
            "lot_id": "LOT-DEMO-001",
            "material_code": "DEMO-ALLOY-A",
            "quantity": 1,
            "unit": "synthetic_blank",
            "receipt_disposition": "synthetic_accepted_for_demo_only"
        }),
        serde_json::json!({"lot_id":"LOT-DEMO-001"}),
    )?;

    let process_plan = write_synthetic_demo_record(
        bundle_directory,
        "process-plan",
        "requirement",
        "process_plan",
        "PROC-DEMO-001:REV-A",
        Some(&part_config_digest),
        "The synthetic manufacturing process plan is explicitly linked to the design and material specification.",
        vec![
            (format!("urn:aero-commons:demo:component-lifecycle:v0.1:part-design-baseline"), part_design.clone(), "uses_input".to_owned()),
            (format!("urn:aero-commons:demo:component-lifecycle:v0.1:material-specification"), material_spec.clone(), "uses_input".to_owned())
        ],
        "manufacturing_process_plan",
        serde_json::json!({
            "process_plan_id": "PROC-DEMO-001",
            "revision": "A",
            "operations": ["setup", "machine", "deburr", "inspect"],
            "special_process": false,
            "qualification_status": "not_applicable_in_synthetic_demo"
        }),
        serde_json::json!({"process_plan_id":"PROC-DEMO-001"}),
    )?;

    let calibration = write_synthetic_demo_record(
        bundle_directory,
        "measurement-device-calibration",
        "inspection",
        "calibration",
        "CAL-DEMO-001",
        None,
        "The synthetic measurement-device calibration record is current within the declared demo interval.",
        vec![],
        "measurement_device_calibration",
        serde_json::json!({
            "instrument_id": "GAUGE-DEMO-001",
            "calibration_id": "CAL-DEMO-001",
            "calibrated_at": "2026-12-01T00:00:00Z",
            "valid_until": "2027-12-01T00:00:00Z",
            "traceability": "synthetic_reference_only"
        }),
        serde_json::json!({"instrument_id":"GAUGE-DEMO-001"}),
    )?;

    let manufacturing = write_synthetic_demo_record(
        bundle_directory,
        "manufacturing-execution",
        "manufacturing_operation",
        "part_instance",
        "SIM-BRACKET-001:SN-DEMO-0001",
        Some(&part_config_digest),
        "The synthetic manufacturing execution is linked to the exact design, material lot, and process plan.",
        vec![
            (format!("urn:aero-commons:demo:component-lifecycle:v0.1:part-design-baseline"), part_design.clone(), "uses_input".to_owned()),
            (format!("urn:aero-commons:demo:component-lifecycle:v0.1:material-lot-receipt"), material_lot.clone(), "manufactured_from".to_owned()),
            (format!("urn:aero-commons:demo:component-lifecycle:v0.1:process-plan"), process_plan.clone(), "uses_input".to_owned())
        ],
        "manufacturing_execution",
        serde_json::json!({
            "execution_id": "RUN-DEMO-001",
            "part_number": "SIM-BRACKET-001",
            "part_revision": "A",
            "serial_number": "SN-DEMO-0001",
            "material_lot": "LOT-DEMO-001",
            "process_plan": "PROC-DEMO-001:REV-A",
            "operator_id": "TECH-DEMO-001",
            "completion_state": "synthetic_completed"
        }),
        serde_json::json!({"serial_number":"SN-DEMO-0001","operator_id":"TECH-DEMO-001"}),
    )?;

    let measurement = write_synthetic_demo_record(
        bundle_directory,
        "dimensional-measurement",
        "measurement",
        "part_instance",
        "SIM-BRACKET-001:SN-DEMO-0001",
        Some(&part_config_digest),
        "The synthetic dimensional measurement is bound to the manufacturing execution and the stated calibration record.",
        vec![
            (format!("urn:aero-commons:demo:component-lifecycle:v0.1:manufacturing-execution"), manufacturing.clone(), "measures".to_owned()),
            (format!("urn:aero-commons:demo:component-lifecycle:v0.1:measurement-device-calibration"), calibration.clone(), "uses_input".to_owned()),
            (format!("urn:aero-commons:demo:component-lifecycle:v0.1:part-design-baseline"), part_design.clone(), "verifies".to_owned())
        ],
        "dimensional_measurement",
        serde_json::json!({
            "characteristic_id": "DIM-DEMO-001",
            "measurand": "synthetic_overall_length",
            "value": 100.0,
            "unit": "mm",
            "expanded_uncertainty": 0.05,
            "uncertainty_unit": "mm",
            "instrument_id": "GAUGE-DEMO-001",
            "calibration_id": "CAL-DEMO-001",
            "acceptance_disposition": "synthetic_within_demo_limits"
        }),
        serde_json::json!({"instrument_id":"GAUGE-DEMO-001","calibration_id":"CAL-DEMO-001"}),
    )?;

    let inspection = write_synthetic_demo_record(
        bundle_directory,
        "independent-inspection",
        "inspection",
        "part_instance",
        "SIM-BRACKET-001:SN-DEMO-0001",
        Some(&part_config_digest),
        "The synthetic independent inspection was performed by an actor distinct from the manufacturing technician.",
        vec![
            (format!("urn:aero-commons:demo:component-lifecycle:v0.1:manufacturing-execution"), manufacturing.clone(), "verifies".to_owned()),
            (format!("urn:aero-commons:demo:component-lifecycle:v0.1:dimensional-measurement"), measurement.clone(), "verifies".to_owned())
        ],
        "independent_inspection",
        serde_json::json!({
            "inspection_id": "INS-DEMO-001",
            "technician_id": "TECH-DEMO-001",
            "inspector_id": "INSPECTOR-DEMO-002",
            "independent": true,
            "disposition": "synthetic_accepted"
        }),
        serde_json::json!({"technician_id":"TECH-DEMO-001","inspector_id":"INSPECTOR-DEMO-002"}),
    )?;

    let acceptance = write_synthetic_demo_record(
        bundle_directory,
        "part-acceptance",
        "claim",
        "part_instance",
        "SIM-BRACKET-001:SN-DEMO-0001",
        Some(&part_config_digest),
        "Within this synthetic demonstration, the component's declared material, process, measurement, and independent-inspection records form a complete evidence chain.",
        vec![
            (format!("urn:aero-commons:demo:component-lifecycle:v0.1:material-lot-receipt"), material_lot.clone(), "manufactured_from".to_owned()),
            (format!("urn:aero-commons:demo:component-lifecycle:v0.1:manufacturing-execution"), manufacturing.clone(), "verifies".to_owned()),
            (format!("urn:aero-commons:demo:component-lifecycle:v0.1:dimensional-measurement"), measurement.clone(), "measures".to_owned()),
            (format!("urn:aero-commons:demo:component-lifecycle:v0.1:independent-inspection"), inspection.clone(), "verifies".to_owned())
        ],
        "component_evidence_acceptance",
        serde_json::json!({
            "part_number": "SIM-BRACKET-001",
            "part_revision": "A",
            "serial_number": "SN-DEMO-0001",
            "disposition": "supported_within_synthetic_demo_only"
        }),
        serde_json::json!({"part_number":"SIM-BRACKET-001","serial_number":"SN-DEMO-0001"}),
    )?;

    let installation = write_synthetic_demo_record(
        bundle_directory,
        "aircraft-installation",
        "configuration_snapshot",
        "aircraft_instance",
        "SYNTHETIC-AIRCRAFT-001",
        Some(&aircraft_config_digest),
        "The synthetic installation event binds the component serial to one declared aircraft configuration and installation position.",
        vec![
            (format!("urn:aero-commons:demo:component-lifecycle:v0.1:aircraft-config-baseline"), aircraft_config.clone(), "uses_input".to_owned()),
            (format!("urn:aero-commons:demo:component-lifecycle:v0.1:part-acceptance"), acceptance.clone(), "installed_at".to_owned())
        ],
        "component_installation",
        serde_json::json!({
            "aircraft_id": "SYNTHETIC-AIRCRAFT-001",
            "position_id": "FWD-EQUIPMENT-BRACKET",
            "part_number": "SIM-BRACKET-001",
            "part_revision": "A",
            "serial_number": "SN-DEMO-0001",
            "configuration_revision": "CONFIG-A",
            "installation_state": "synthetic_installed"
        }),
        serde_json::json!({"position_id":"FWD-EQUIPMENT-BRACKET","serial_number":"SN-DEMO-0001"}),
    )?;

    let maintenance_event = write_synthetic_demo_record(
        bundle_directory,
        "maintenance-task-event",
        "maintenance_event",
        "aircraft_instance",
        "SYNTHETIC-AIRCRAFT-001",
        Some(&aircraft_config_digest),
        "The synthetic maintenance event records a completed task, a separate inspector, and no deferred critical task.",
        vec![
            (format!("urn:aero-commons:demo:component-lifecycle:v0.1:aircraft-installation"), installation.clone(), "uses_input".to_owned())
        ],
        "maintenance_task_event",
        serde_json::json!({
            "work_order_id": "WO-DEMO-001",
            "task_id": "TASK-DEMO-INSPECT-001",
            "status": "synthetic_completed",
            "technician_id": "TECH-DEMO-003",
            "independent_inspector_id": "INSPECTOR-DEMO-004",
            "criticality": "safety_critical_demo_label_only",
            "deferred": false
        }),
        serde_json::json!({"work_order_id":"WO-DEMO-001","task_id":"TASK-DEMO-INSPECT-001"}),
    )?;

    let work_order = write_synthetic_demo_record(
        bundle_directory,
        "maintenance-work-order-closeout",
        "work_order",
        "aircraft_instance",
        "SYNTHETIC-AIRCRAFT-001",
        Some(&aircraft_config_digest),
        "The synthetic maintenance work order is closed and references its completed task and the installed configuration.",
        vec![
            (format!("urn:aero-commons:demo:component-lifecycle:v0.1:aircraft-installation"), installation.clone(), "uses_input".to_owned()),
            (format!("urn:aero-commons:demo:component-lifecycle:v0.1:maintenance-task-event"), maintenance_event.clone(), "verifies".to_owned()),
            (format!("urn:aero-commons:demo:component-lifecycle:v0.1:measurement-device-calibration"), calibration.clone(), "uses_input".to_owned())
        ],
        "maintenance_work_order_closeout",
        serde_json::json!({
            "work_order_id": "WO-DEMO-001",
            "opened_at": "2026-12-20T09:00:00Z",
            "closed_at": "2026-12-20T10:00:00Z",
            "required_tasks": ["TASK-DEMO-INSPECT-001"],
            "completed_tasks": ["TASK-DEMO-INSPECT-001"],
            "deferred_critical_tasks": [],
            "work_order_state": "synthetic_closed"
        }),
        serde_json::json!({"work_order_id":"WO-DEMO-001","closed":true}),
    )?;

    let functional_test = write_synthetic_demo_record(
        bundle_directory,
        "post-maintenance-functional-test",
        "measurement",
        "aircraft_instance",
        "SYNTHETIC-AIRCRAFT-001",
        Some(&aircraft_config_digest),
        "The synthetic post-maintenance functional-test result is linked to the closed work order, installation, and calibration identity.",
        vec![
            (format!("urn:aero-commons:demo:component-lifecycle:v0.1:maintenance-work-order-closeout"), work_order.clone(), "verifies".to_owned()),
            (format!("urn:aero-commons:demo:component-lifecycle:v0.1:aircraft-installation"), installation.clone(), "uses_input".to_owned()),
            (format!("urn:aero-commons:demo:component-lifecycle:v0.1:measurement-device-calibration"), calibration.clone(), "uses_input".to_owned())
        ],
        "post_maintenance_functional_test",
        serde_json::json!({
            "test_id": "TEST-DEMO-POST-MAINT-001",
            "test_kind": "synthetic_ground_functional",
            "result": "pass_within_synthetic_limits",
            "instrument_id": "GAUGE-DEMO-001",
            "calibration_id": "CAL-DEMO-001",
            "deployment_digest": "sha256:synthetic-not-a-real-deployment-digest",
            "configuration_identity": "CONFIG-A"
        }),
        serde_json::json!({"test_id":"TEST-DEMO-POST-MAINT-001","calibration_id":"CAL-DEMO-001"}),
    )?;

    let final_review = write_synthetic_demo_record(
        bundle_directory,
        "return-to-service-evidence-review",
        "claim",
        "return_to_service_evidence_set",
        "SYNTHETIC-RTS-EVIDENCE-001",
        Some(&aircraft_config_digest),
        "The supplied synthetic component lifecycle bundle is internally complete under the declared demo checks. This is not an actual maintenance release, return-to-service approval, or airworthiness finding.",
        vec![
            (format!("urn:aero-commons:demo:component-lifecycle:v0.1:aircraft-installation"), installation, "uses_input".to_owned()),
            (format!("urn:aero-commons:demo:component-lifecycle:v0.1:part-acceptance"), acceptance, "verifies".to_owned()),
            (format!("urn:aero-commons:demo:component-lifecycle:v0.1:maintenance-task-event"), maintenance_event, "verifies".to_owned()),
            (format!("urn:aero-commons:demo:component-lifecycle:v0.1:maintenance-work-order-closeout"), work_order, "verifies".to_owned()),
            (format!("urn:aero-commons:demo:component-lifecycle:v0.1:post-maintenance-functional-test"), functional_test, "verifies".to_owned())
        ],
        "synthetic_return_to_service_evidence_review",
        serde_json::json!({
            "evidence_disposition": "complete_within_synthetic_demo_only",
            "actual_release_authority": null,
            "actual_maintenance_release": false,
            "airworthiness_claim": false
        }),
        serde_json::json!({"not_a_maintenance_release":true,"not_airworthiness":true}),
    )?;

    let _ = final_review;
    audit_bundle_directory(schema_path, bundle_directory)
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

    if verification_state == "verified" && artifact_count == 0 {
        issues.push("verified record requires at least one evidence artifact".to_owned());
    }

    if claim_status == "supported" && claim_level != "research" {
        issues.push(
            "v0.1 refuses SUPPORTED claims above research level until cryptographic signer, authority, and domain-specific independent-verification resolution is implemented".to_owned(),
        );
    }

    if record_kind == "external_approval" {
        issues.push(
            "v0.1 refuses external_approval records because cryptographic signature and regulatory-authority trust resolution is not implemented".to_owned(),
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
            input_canonical_sha256: None,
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
                input_canonical_sha256: None,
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
                input_canonical_sha256: canonical.as_deref().map(sha256_hex),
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
    let verification_state = instance
        .pointer("/verification/state")
        .and_then(Value::as_str)
        .unwrap_or("");
    if verification_state == "verified" || record_kind == "external_approval" {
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
        input_canonical_sha256: canonical.as_deref().map(sha256_hex),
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
    fn verified_record_requires_at_least_one_artifact() {
        let validator = compile_schema(&schema_text()).expect("schema compiles");
        let path = repo_root()
            .join("schemas/aero-commons/fixtures/evidence-record-positive.json");
        let raw = fs::read_to_string(path).expect("positive fixture");
        let mut record: Value = serde_json::from_str(&raw).expect("fixture JSON");
        record["verification"]["state"] = Value::String("verified".to_owned());
        record["artifacts"] = Value::Array(Vec::new());
        let provisional = serde_json::to_string(&record).expect("serialize provisional record");
        let digest = canonical_payload_sha256(&provisional).expect("payload digest");
        record["integrity"]["payload_digest"]["value"] = Value::String(digest);
        let complete = serde_json::to_string(&record).expect("serialize complete record");
        let report = audit_fixture(
            "evidence-record-negative-verified-without-artifact.json",
            &complete,
            &validator,
        );
        assert!(report.passed, "{:#?}", report);
        assert!(!report.actual_valid);
        assert!(report.errors.iter().any(|error| {
            error.contains("verified record requires at least one evidence artifact")
        }));
    }

    #[test]
    fn verified_record_requires_a_matching_payload_digest() {
        let validator = compile_schema(&schema_text()).expect("schema compiles");
        let path = repo_root()
            .join("schemas/aero-commons/fixtures/evidence-record-positive.json");
        let raw = fs::read_to_string(path).expect("positive fixture");
        let mut record: Value = serde_json::from_str(&raw).expect("fixture JSON");
        record["verification"]["state"] = Value::String("verified".to_owned());
        let mutated = serde_json::to_string(&record).expect("serialize verified record");
        let report = audit_fixture(
            "evidence-record-positive-verified-placeholder-digest.json",
            &mutated,
            &validator,
        );
        assert!(!report.passed);
        assert!(!report.actual_valid);
        assert!(report.errors.iter().any(|error| {
            error.contains("payload_digest does not match the canonical payload")
        }));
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
        instance["assertion"]["claim_level"] = Value::String("research".to_owned());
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

    fn supported_bundle_record(
        record_id: &str,
        dependencies: Vec<(&str, String)>,
    ) -> String {
        let path = repo_root()
            .join("schemas/aero-commons/fixtures/evidence-record-positive.json");
        let raw = fs::read_to_string(path).expect("positive fixture");
        let mut record: Value = serde_json::from_str(&raw).expect("fixture JSON");
        record["record_id"] = Value::String(record_id.to_owned());
        record["assertion"]["status"] = Value::String("supported".to_owned());
        record["assertion"]["claim_level"] = Value::String("research".to_owned());
        record["verification"]["state"] = Value::String("verified".to_owned());
        record["dependencies"] = Value::Array(
            dependencies
                .into_iter()
                .map(|(dependency_id, required_digest)| {
                    serde_json::json!({
                        "record_id": dependency_id,
                        "required_digest": required_digest,
                        "relationship": "uses_input"
                    })
                })
                .collect(),
        );

        let provisional = serde_json::to_string(&record).expect("serialize provisional record");
        let digest = canonical_payload_sha256(&provisional).expect("compute payload digest");
        record["integrity"]["payload_digest"]["value"] = Value::String(digest);
        serde_json::to_string(&record).expect("serialize final record")
    }

    #[test]
    fn synthetic_component_lifecycle_demo_is_closed_and_tamper_evident() {
        use std::time::{SystemTime, UNIX_EPOCH};

        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock after epoch")
            .as_nanos();
        let bundle = std::env::temp_dir().join(format!(
            "aero-commons-lifecycle-demo-test-{}-{nonce}",
            std::process::id()
        ));
        let schema = repo_root().join("schemas/aero-commons/evidence-record-0.1.schema.json");

        let report = write_synthetic_component_lifecycle_demo(&bundle, &schema)
            .expect("generate and audit synthetic component lifecycle bundle");
        assert!(report.all_passed, "{:#?}", report);
        assert_eq!(report.record_count, 15);
        assert_eq!(report.individually_valid_count, 15);
        assert_eq!(report.artifact_issue_count, 0);
        assert_eq!(report.dependency_issue_count, 0);

        let record_path = fs::read_dir(&bundle)
            .expect("read bundle")
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .find(|path| {
                path.extension().and_then(|extension| extension.to_str()) == Some("json")
            })
            .expect("at least one demo record");
        let record: Value = serde_json::from_slice(
            &fs::read(&record_path).expect("read demo record"),
        )
        .expect("parse demo record");
        let artifact_digest = record
            .pointer("/artifacts/0/content_digest/value")
            .and_then(Value::as_str)
            .expect("artifact digest");
        let artifact_path = bundle.join("artifacts/sha256").join(artifact_digest);
        fs::write(&artifact_path, b"tampered evidence bytes")
            .expect("tamper with demo artifact");

        let failed = audit_bundle_directory(&schema, &bundle)
            .expect("audit tampered demo bundle");
        assert!(!failed.all_passed);
        assert_eq!(failed.artifact_issue_count, 1);

        let _ = fs::remove_dir_all(bundle);
    }

    #[test]
    fn content_addressed_artifact_store_detects_tampering() {
        use std::time::{SystemTime, UNIX_EPOCH};

        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock after epoch")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "aero-commons-artifact-test-{}-{nonce}",
            std::process::id()
        ));
        let artifact_dir = root.join("artifacts/sha256");
        fs::create_dir_all(&artifact_dir).expect("create artifact directories");

        let bytes = b"synthetic calibrated-measurement artifact\n";
        let digest = sha256_hex(bytes);
        let artifact_path = artifact_dir.join(&digest);
        fs::write(&artifact_path, bytes).expect("write content-addressed artifact");
        let artifact = serde_json::json!({
            "artifact_id": "synthetic-measurement-artifact",
            "media_type": "application/octet-stream",
            "uri": format!("artifact://sha256/{digest}"),
            "content_digest": { "algorithm": "sha-256", "value": digest },
            "size_bytes": bytes.len()
        });
        assert!(verify_bundle_artifact_reference(&root, &artifact).is_ok());

        fs::write(&artifact_path, b"tampered bytes").expect("mutate artifact");
        let error = verify_bundle_artifact_reference(&root, &artifact)
            .expect_err("tampering must not pass");
        assert!(error.contains("size mismatch") || error.contains("SHA-256 mismatch"));

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn content_addressed_artifact_store_rejects_uri_escape() {
        let artifact = serde_json::json!({
            "artifact_id": "unsafe-artifact",
            "uri": "artifact://sha256/../../outside",
            "content_digest": {
                "algorithm": "sha-256",
                "value": "a".repeat(64)
            },
            "size_bytes": 0
        });
        let root = std::env::temp_dir();
        let error = verify_bundle_artifact_reference(&root, &artifact)
            .expect_err("non-content-addressed URI must not pass");
        assert!(error.contains("offline artifact URI must exactly equal"));
    }

    #[test]
    fn bundle_accepts_exact_verified_dependency_digest() {
        let validator = compile_schema(&schema_text()).expect("schema compiles");
        let parent = supported_bundle_record("part-evidence-001", vec![]);
        let parent_digest = canonical_payload_sha256(&parent).expect("parent digest");
        let child = supported_bundle_record(
            "design-claim-001",
            vec![("part-evidence-001", format!("sha256:{parent_digest}"))],
        );
        let records = vec![
            ("evidence-record-positive-parent.json".to_owned(), parent),
            ("evidence-record-positive-child.json".to_owned(), child),
        ];
        let report = audit_record_bundle(&records, &validator);
        assert!(report.all_passed, "{:#?}", report);
    }

    #[test]
    fn bundle_rejects_missing_dependency() {
        let validator = compile_schema(&schema_text()).expect("schema compiles");
        let child = supported_bundle_record(
            "design-claim-002",
            vec![("missing-part-evidence", format!("sha256:{}", "a".repeat(64)))],
        );
        let records = vec![("evidence-record-positive-child.json".to_owned(), child)];
        let report = audit_record_bundle(&records, &validator);
        assert!(!report.all_passed);
        assert!(report.dependency_issues.iter().any(|issue| {
            issue.reason.contains("absent from the supplied bundle")
        }));
    }

    #[test]
    fn bundle_rejects_unverified_dependency() {
        let validator = compile_schema(&schema_text()).expect("schema compiles");
        let path = repo_root()
            .join("schemas/aero-commons/fixtures/evidence-record-positive.json");
        let raw = fs::read_to_string(path).expect("positive fixture");
        let mut parent_value: Value = serde_json::from_str(&raw).expect("fixture JSON");
        parent_value["record_id"] = Value::String("unverified-part-evidence".to_owned());
        parent_value["assertion"]["status"] = Value::String("incomplete".to_owned());
        parent_value["verification"]["state"] = Value::String("not_verified".to_owned());
        let parent = serde_json::to_string(&parent_value).expect("serialize parent");
        let parent_digest = canonical_payload_sha256(&parent).expect("parent digest");
        let child = supported_bundle_record(
            "design-claim-004",
            vec![("unverified-part-evidence", format!("sha256:{parent_digest}"))],
        );
        let records = vec![
            ("evidence-record-positive-parent.json".to_owned(), parent),
            ("evidence-record-positive-child.json".to_owned(), child),
        ];
        let report = audit_record_bundle(&records, &validator);
        assert!(!report.all_passed);
        assert!(report.dependency_issues.iter().any(|issue| {
            issue.reason.contains("not 'verified'")
        }));
    }

    #[test]
    fn bundle_rejects_unverified_transitive_dependency() {
        let validator = compile_schema(&schema_text()).expect("schema compiles");

        let path = repo_root()
            .join("schemas/aero-commons/fixtures/evidence-record-positive.json");
        let raw = fs::read_to_string(path).expect("positive fixture");

        let mut calibration_value: Value =
            serde_json::from_str(&raw).expect("fixture JSON");
        calibration_value["record_id"] = Value::String("calibration-record".to_owned());
        calibration_value["assertion"]["status"] = Value::String("incomplete".to_owned());
        calibration_value["verification"]["state"] =
            Value::String("not_verified".to_owned());
        let calibration =
            serde_json::to_string(&calibration_value).expect("serialize calibration");

        let mut measurement_value: Value =
            serde_json::from_str(&raw).expect("fixture JSON");
        measurement_value["record_id"] = Value::String("verified-measurement".to_owned());
        measurement_value["record_kind"] = Value::String("measurement".to_owned());
        let _ = measurement_value
            .as_object_mut()
            .expect("record object")
            .remove("assertion");
        measurement_value["verification"]["state"] = Value::String("verified".to_owned());
        measurement_value["dependencies"] = serde_json::json!([{
            "record_id": "calibration-record",
            "required_digest": format!(
                "sha256:{}",
                canonical_payload_sha256(&calibration).expect("calibration digest")
            ),
            "relationship": "uses_input"
        }]);
        let provisional =
            serde_json::to_string(&measurement_value).expect("serialize provisional measurement");
        let measurement_digest =
            canonical_payload_sha256(&provisional).expect("measurement payload digest");
        measurement_value["integrity"]["payload_digest"]["value"] =
            Value::String(measurement_digest);
        let measurement =
            serde_json::to_string(&measurement_value).expect("serialize measurement");

        let child = supported_bundle_record(
            "supported-design-claim",
            vec![(
                "verified-measurement",
                format!(
                    "sha256:{}",
                    canonical_payload_sha256(&measurement).expect("measurement digest")
                ),
            )],
        );
        let records = vec![
            ("evidence-record-positive-calibration.json".to_owned(), calibration),
            ("evidence-record-positive-measurement.json".to_owned(), measurement),
            ("evidence-record-positive-design.json".to_owned(), child),
        ];
        let report = audit_record_bundle(&records, &validator);
        assert!(!report.all_passed);
        assert!(report.dependency_issues.iter().any(|issue| {
            issue.record_id == "verified-measurement"
                && issue.reason.contains("not 'verified'")
        }));
    }

    #[test]
    fn bundle_rejects_cyclic_dependencies() {
        let validator = compile_schema(&schema_text()).expect("schema compiles");
        let a = supported_bundle_record(
            "cycle-a",
            vec![("cycle-b", format!("sha256:{}", "a".repeat(64)))],
        );
        let b = supported_bundle_record(
            "cycle-b",
            vec![("cycle-a", format!("sha256:{}", "b".repeat(64)))],
        );
        let records = vec![
            ("evidence-record-positive-a.json".to_owned(), a),
            ("evidence-record-positive-b.json".to_owned(), b),
        ];
        let report = audit_record_bundle(&records, &validator);
        assert!(!report.all_passed);
        assert!(report.dependency_issues.iter().any(|issue| {
            issue.dependency_id == "<cycle>"
        }));
    }

    #[test]
    fn bundle_rejects_dependency_digest_mismatch() {
        let validator = compile_schema(&schema_text()).expect("schema compiles");
        let parent = supported_bundle_record("part-evidence-003", vec![]);
        let child = supported_bundle_record(
            "design-claim-003",
            vec![("part-evidence-003", format!("sha256:{}", "a".repeat(64)))],
        );
        let records = vec![
            ("evidence-record-positive-parent.json".to_owned(), parent),
            ("evidence-record-positive-child.json".to_owned(), child),
        ];
        let report = audit_record_bundle(&records, &validator);
        assert!(!report.all_passed);
        assert!(report.dependency_issues.iter().any(|issue| {
            issue.reason.contains("does not match the referenced canonical payload digest")
        }));
    }

    #[test]
    fn schema_compiles_offline_and_rejects_external_references() {
        let schema = schema_text();
        compile_schema(&schema).expect("Aero-commons schema should compile offline");

        let external = r#"{"$schema":"https://json-schema.org/draft/2020-12/schema","$ref":"https://example.invalid/schema.json"}"#;
        assert!(compile_schema(external).is_err());
    }

    #[test]
    fn missing_artifact_digest_fixture_has_an_isolated_schema_failure() {
        let schema = schema_text();
        let validator = compile_schema(&schema).expect("schema compiles");
        let path = repo_root()
            .join("schemas/aero-commons/fixtures/evidence-record-negative-missing-digest.json");
        let raw = fs::read_to_string(path).expect("negative fixture");
        let report = audit_fixture(
            "evidence-record-negative-missing-digest.json",
            &raw,
            &validator,
        );
        assert!(report.passed, "{:#?}", report);
        assert!(!report.actual_valid);
        assert!(report.errors.iter().any(|error| error.contains("content_digest")));
        assert!(!report.errors.iter().any(|error| error.contains("claim_level")));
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
    fn supported_claim_above_research_ceiling_is_refused() {
        let validator = compile_schema(&schema_text()).expect("schema compiles");
        let path = repo_root()
            .join("schemas/aero-commons/fixtures/evidence-record-positive.json");
        let raw = fs::read_to_string(path).expect("positive fixture");
        let mut instance: Value = serde_json::from_str(&raw).expect("fixture JSON");
        instance["assertion"]["status"] = Value::String("supported".to_owned());
        instance["assertion"]["claim_level"] = Value::String("software_in_loop".to_owned());
        instance["verification"]["state"] = Value::String("verified".to_owned());
        let provisional = serde_json::to_string(&instance).expect("serialize provisional record");
        let digest = canonical_payload_sha256(&provisional).expect("payload digest");
        instance["integrity"]["payload_digest"]["value"] = Value::String(digest);
        let complete = serde_json::to_string(&instance).expect("serialize complete record");
        let report = audit_fixture(
            "evidence-record-negative-supported-above-research-ceiling.json",
            &complete,
            &validator,
        );
        assert!(report.passed, "{:#?}", report);
        assert!(!report.actual_valid);
        assert!(report.errors.iter().any(|error| {
            error.contains("refuses SUPPORTED claims above research level")
        }));
    }

    #[test]
    fn external_approval_is_refused_without_authority_trust_resolver() {
        let validator = compile_schema(&schema_text()).expect("schema compiles");
        let path = repo_root()
            .join("schemas/aero-commons/fixtures/evidence-record-positive.json");
        let raw = fs::read_to_string(path).expect("positive fixture");
        let mut instance: Value = serde_json::from_str(&raw).expect("fixture JSON");
        instance["record_kind"] = Value::String("external_approval".to_owned());
        instance["assertion"]["status"] = Value::String("supported".to_owned());
        instance["assertion"]["claim_level"] = Value::String("regulatory_approval".to_owned());
        instance["verification"]["state"] = Value::String("verified".to_owned());
        instance["authority"]["authority_type"] = Value::String("regulatory_authority".to_owned());
        let provisional = serde_json::to_string(&instance).expect("serialize provisional record");
        let digest = canonical_payload_sha256(&provisional).expect("payload digest");
        instance["integrity"]["payload_digest"]["value"] = Value::String(digest);
        let complete = serde_json::to_string(&instance).expect("serialize complete record");
        let report = audit_fixture(
            "evidence-record-negative-external-approval-without-trust.json",
            &complete,
            &validator,
        );
        assert!(report.passed, "{:#?}", report);
        assert!(!report.actual_valid);
        assert!(report.errors.iter().any(|error| {
            error.contains("refuses external_approval records")
        }));
    }

    #[test]
    fn supported_claim_requires_verified_evidence() {
        let validator = compile_schema(&schema_text()).expect("schema compiles");
        let path = repo_root()
            .join("schemas/aero-commons/fixtures/evidence-record-positive.json");
        let raw = fs::read_to_string(path).expect("positive fixture");
        let mut instance: Value = serde_json::from_str(&raw).expect("fixture JSON");
        instance["assertion"]["status"] = Value::String("supported".to_owned());
        instance["assertion"]["claim_level"] = Value::String("research".to_owned());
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
