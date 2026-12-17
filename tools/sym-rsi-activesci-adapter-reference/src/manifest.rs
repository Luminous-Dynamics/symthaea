//! Pinned upstream provenance and offline fixture validation.
//!
//! Git blob SHA-1 is computed over the exact upstream file bytes using Git's
//! `blob <len>\\0<bytes>` framing. The local JSON fixtures are copied verbatim
//! from the MIT-licensed upstream repository snapshot; hidden oracle labels or
//! private benchmark data are not included in the candidate-visible interface.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha1::{Digest, Sha1};
use std::collections::BTreeSet;

pub const MANIFEST_SCHEMA_VERSION: u16 = 1;
pub const UPSTREAM_REPOSITORY: &str = "scientific-discovery/LLM-AutoSciLab";
pub const UPSTREAM_COMMIT: &str = "467fa184ba537d26b2228ee3f3a8c052d9bfca58";

pub const CHEM_PUBLIC_RECORDS: usize = 27;
pub const GRN_CURATED_PUBLIC_RECORDS: usize = 5;
pub const GRN_NOISE_PUBLIC_RECORDS: usize = 18;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinnedFileV1 {
    pub path: String,
    pub git_blob_sha: String,
    pub role: String,
    pub public_records: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UpstreamPinV1 {
    pub repository: String,
    pub commit: String,
    pub license: String,
    pub third_party_license_inventory: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReportedPaperScopeV1 {
    pub chemistry_tasks: usize,
    pub grn_tasks: usize,
    pub newtonbench_domains: usize,
    pub scope_status: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublicFixtureScopeV1 {
    pub chemistry_noise_records: usize,
    pub grn_curated_examples: usize,
    pub grn_prompt_noise_records: usize,
    pub scope_status: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompatibilityManifestV0 {
    pub schema_version: u16,
    pub adapter_id: String,
    pub status: String,
    pub upstream: UpstreamPinV1,
    pub paper_reported_scope: ReportedPaperScopeV1,
    pub locally_pinned_public_scope: PublicFixtureScopeV1,
    pub explicit_non_equivalence: String,
    pub task_level_data_rights: String,
    pub hidden_truth_policy: String,
    pub files: Vec<PinnedFileV1>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ManifestValidationError {
    InvalidJson,
    UnsupportedSchema,
    WrongUpstreamRepository,
    WrongUpstreamCommit,
    UnsupportedRootLicense,
    ThirdPartyLicenseAuditRequired,
    PaperScopeMismatch,
    PublicScopeMismatch,
    FullCoverageMisrepresented,
    MissingRequiredPin(String),
    InvalidGitBlobSha(String),
    InvalidPinnedFile(String),
    DuplicatePinnedPath(String),
    FixtureBlobMismatch(String),
    FixtureNotArray(String),
    WrongFixtureCount {
        name: String,
        expected: usize,
        actual: usize,
    },
    MissingTaskId {
        name: String,
        index: usize,
    },
    DuplicateTaskId {
        name: String,
        id: String,
    },
}

impl std::fmt::Display for ManifestValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ManifestValidationError {}

pub fn git_blob_sha1(bytes: &[u8]) -> String {
    // Git hashes the exact bytes of `blob <length>\0<content>`.
    // Build the NUL byte explicitly to avoid escaping ambiguity.
    let mut framed = Vec::with_capacity(5 + 20 + bytes.len());
    framed.extend_from_slice(b"blob ");
    framed.extend_from_slice(bytes.len().to_string().as_bytes());
    framed.push(0_u8);
    framed.extend_from_slice(bytes);

    let mut hasher = Sha1::new();
    hasher.update(&framed);
    encode_hex(&hasher.finalize())
}

pub fn validate_compatibility_fixtures(
    manifest_bytes: &[u8],
    chem_noise_bytes: &[u8],
    grn_examples_bytes: &[u8],
    grn_noise_bytes: &[u8],
) -> Result<CompatibilityManifestV0, ManifestValidationError> {
    let manifest: CompatibilityManifestV0 =
        serde_json::from_slice(manifest_bytes).map_err(|_| ManifestValidationError::InvalidJson)?;

    if manifest.schema_version != MANIFEST_SCHEMA_VERSION {
        return Err(ManifestValidationError::UnsupportedSchema);
    }
    if manifest.upstream.repository != UPSTREAM_REPOSITORY {
        return Err(ManifestValidationError::WrongUpstreamRepository);
    }
    if manifest.upstream.commit != UPSTREAM_COMMIT {
        return Err(ManifestValidationError::WrongUpstreamCommit);
    }
    if manifest.upstream.license != "MIT" {
        return Err(ManifestValidationError::UnsupportedRootLicense);
    }
    if manifest.upstream.third_party_license_inventory != "REQUIRES_AUDIT_BEFORE_REUSE" {
        return Err(ManifestValidationError::ThirdPartyLicenseAuditRequired);
    }
    if manifest.paper_reported_scope.chemistry_tasks != 57
        || manifest.paper_reported_scope.grn_tasks != 45
        || manifest.paper_reported_scope.newtonbench_domains != 12
    {
        return Err(ManifestValidationError::PaperScopeMismatch);
    }
    if manifest.locally_pinned_public_scope.chemistry_noise_records != CHEM_PUBLIC_RECORDS
        || manifest.locally_pinned_public_scope.grn_curated_examples != GRN_CURATED_PUBLIC_RECORDS
        || manifest
            .locally_pinned_public_scope
            .grn_prompt_noise_records
            != GRN_NOISE_PUBLIC_RECORDS
    {
        return Err(ManifestValidationError::PublicScopeMismatch);
    }
    if manifest.status != "PUBLIC_FIXTURE_SUBSET_ONLY"
        || !manifest
            .explicit_non_equivalence
            .contains("not evidence of a complete reproduction")
        || manifest.locally_pinned_public_scope.scope_status != "EXACT_PINNED_PUBLIC_MANIFESTS_ONLY"
        || manifest.task_level_data_rights != "NOT_ADMITTED_UNTIL_TASK_AND_DATA_LICENSE_REVIEW"
        || !manifest.hidden_truth_policy.contains("evaluator-only")
    {
        return Err(ManifestValidationError::FullCoverageMisrepresented);
    }

    // Validate the entire pin table before resolving required authority files.
    // Otherwise a duplicate/path-confused extra entry could hide behind find().
    let mut pinned_paths = BTreeSet::new();
    for item in &manifest.files {
        let unsafe_path = item.path.trim().is_empty()
            || item.path.starts_with('/')
            || item.path.contains('\\')
            || item
                .path
                .split('/')
                .any(|segment| segment.is_empty() || segment == "." || segment == "..");
        if unsafe_path || item.role.trim().is_empty() || !is_git_sha1(&item.git_blob_sha) {
            return Err(ManifestValidationError::InvalidPinnedFile(
                item.path.clone(),
            ));
        }
        if !pinned_paths.insert(item.path.as_str()) {
            return Err(ManifestValidationError::DuplicatePinnedPath(
                item.path.clone(),
            ));
        }
    }

    let expected_pins = [
        ("README.md", "924630da2b870947e0ff1df752bd9c449bdbaaf9"),
        ("LICENSE", "98192d7b26e0a724fd2caef9e05916a6cdca7dad"),
        (
            "autoscilab/oracle/chembench.py",
            "7177046d831e9be3621d6a88fe6f4bc37b91ad9d",
        ),
        (
            "autoscilab/oracle/grnbench.py",
            "698079d505d8b5c8bf380e8ecce0872d71eadec6",
        ),
        (
            "configs/noise_studies/chembench_llm_autoscilab_noise27.json",
            "aa5b8f74ce28dc82f100072925eec42f897a009f",
        ),
        (
            "configs/grnbench_llm_autoscilab_examples.json",
            "124580763bc635489ddd6cd8811cda25ba090e7c",
        ),
        (
            "configs/noise_studies/grnbench_prompt_noise18.json",
            "cec85d0c66aa6dd441bc8fa4c59287a6c4411dbc",
        ),
        (
            "THIRD_PARTY_LICENSES.md",
            "ac6a14b72378dea57ce4e3c10ff9761054db0e1a",
        ),
        (
            "requirements.txt",
            "67f576c5bef614762420dd128456034bb2e44785",
        ),
        (
            "scripts/run_all_benchmarks.py",
            "f7b2c397c34845c6293d1f1df1df3fbb2ebb5f99",
        ),
        (
            "scripts/run_chembench_llm_autoscilab_budget.py",
            "713c8d7d7c3addca4cdb47cda15b1ac637c29af6",
        ),
        (
            "scripts/run_grn_prompt_budget.py",
            "8d171b52d370b0e162fb990b30ae1b291ab64b0f",
        ),
        (
            "scripts/run_llm_autoscilab_grn_graph_examples.py",
            "50e602a7ffe01ee4a512e57b203c66f34031d84e",
        ),
    ];

    for (path, sha) in expected_pins {
        let pin = manifest
            .files
            .iter()
            .find(|item| item.path == path)
            .ok_or_else(|| ManifestValidationError::MissingRequiredPin(path.to_owned()))?;
        if !is_git_sha1(&pin.git_blob_sha) || pin.git_blob_sha != sha {
            return Err(ManifestValidationError::InvalidGitBlobSha(path.to_owned()));
        }
    }

    validate_fixture(
        "chem_noise27",
        chem_noise_bytes,
        CHEM_PUBLIC_RECORDS,
        "configs/noise_studies/chembench_llm_autoscilab_noise27.json",
        &manifest,
    )?;
    validate_fixture(
        "grn_examples5",
        grn_examples_bytes,
        GRN_CURATED_PUBLIC_RECORDS,
        "configs/grnbench_llm_autoscilab_examples.json",
        &manifest,
    )?;
    validate_fixture(
        "grn_prompt_noise18",
        grn_noise_bytes,
        GRN_NOISE_PUBLIC_RECORDS,
        "configs/noise_studies/grnbench_prompt_noise18.json",
        &manifest,
    )?;

    Ok(manifest)
}

fn validate_fixture(
    name: &str,
    bytes: &[u8],
    expected_count: usize,
    upstream_path: &str,
    manifest: &CompatibilityManifestV0,
) -> Result<(), ManifestValidationError> {
    let pin = manifest
        .files
        .iter()
        .find(|item| item.path == upstream_path)
        .ok_or_else(|| ManifestValidationError::MissingRequiredPin(upstream_path.to_owned()))?;
    let actual_sha = git_blob_sha1(bytes);
    if actual_sha != pin.git_blob_sha {
        return Err(ManifestValidationError::FixtureBlobMismatch(
            name.to_owned(),
        ));
    }

    let rows: Vec<Value> = serde_json::from_slice(bytes)
        .map_err(|_| ManifestValidationError::FixtureNotArray(name.to_owned()))?;
    if rows.len() != expected_count {
        return Err(ManifestValidationError::WrongFixtureCount {
            name: name.to_owned(),
            expected: expected_count,
            actual: rows.len(),
        });
    }

    let mut ids = BTreeSet::new();
    for (index, row) in rows.iter().enumerate() {
        let id = row
            .get("id")
            .and_then(Value::as_str)
            .filter(|value| !value.trim().is_empty())
            .ok_or_else(|| ManifestValidationError::MissingTaskId {
                name: name.to_owned(),
                index,
            })?;
        if !ids.insert(id.to_owned()) {
            return Err(ManifestValidationError::DuplicateTaskId {
                name: name.to_owned(),
                id: id.to_owned(),
            });
        }
    }
    Ok(())
}

fn is_git_sha1(value: &str) -> bool {
    value.len() == 40
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut result = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        result.push(HEX[(byte >> 4) as usize] as char);
        result.push(HEX[(byte & 0x0f) as usize] as char);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    const MANIFEST: &str = include_str!("../fixtures/compatibility_manifest_v0.json");
    const CHEM: &str = include_str!("../fixtures/chem_noise27.json");
    const GRN_EXAMPLES: &str = include_str!("../fixtures/grn_examples5.json");
    const GRN_NOISE: &str = include_str!("../fixtures/grn_prompt_noise18.json");

    #[test]
    fn exact_pinned_public_fixtures_validate() {
        let result = validate_compatibility_fixtures(
            MANIFEST.as_bytes(),
            CHEM.as_bytes(),
            GRN_EXAMPLES.as_bytes(),
            GRN_NOISE.as_bytes(),
        );
        assert!(result.is_ok(), "{result:?}");
        assert_eq!(result.unwrap().status, "PUBLIC_FIXTURE_SUBSET_ONLY");
    }

    #[test]
    fn wrong_blob_bytes_are_rejected() {
        let mut changed = CHEM.as_bytes().to_vec();
        changed.push(b' ');
        let result = validate_compatibility_fixtures(
            MANIFEST.as_bytes(),
            &changed,
            GRN_EXAMPLES.as_bytes(),
            GRN_NOISE.as_bytes(),
        );
        assert_eq!(
            result,
            Err(ManifestValidationError::FixtureBlobMismatch(
                "chem_noise27".into()
            ))
        );
    }

    #[test]
    fn manifest_cannot_overstate_full_task_coverage() {
        let changed = MANIFEST.replace("PUBLIC_FIXTURE_SUBSET_ONLY", "FULL_57_45_REPRODUCTION");
        let result = validate_compatibility_fixtures(
            changed.as_bytes(),
            CHEM.as_bytes(),
            GRN_EXAMPLES.as_bytes(),
            GRN_NOISE.as_bytes(),
        );
        assert_eq!(
            result,
            Err(ManifestValidationError::FullCoverageMisrepresented)
        );
    }

    #[test]
    fn duplicate_upstream_pin_paths_are_rejected() {
        let mut manifest: CompatibilityManifestV0 = serde_json::from_str(MANIFEST).unwrap();
        manifest.files.push(manifest.files[0].clone());
        let bytes = serde_json::to_vec(&manifest).unwrap();
        let result = validate_compatibility_fixtures(
            &bytes,
            CHEM.as_bytes(),
            GRN_EXAMPLES.as_bytes(),
            GRN_NOISE.as_bytes(),
        );
        assert_eq!(
            result,
            Err(ManifestValidationError::DuplicatePinnedPath(
                "README.md".into()
            ))
        );
    }

    #[test]
    fn path_traversal_in_extra_upstream_pin_is_rejected() {
        let mut manifest: CompatibilityManifestV0 = serde_json::from_str(MANIFEST).unwrap();
        let extra = PinnedFileV1 {
            path: "../outside.txt".into(),
            git_blob_sha: "a".repeat(40),
            role: "untrusted_extra".into(),
            public_records: None,
        };
        manifest.files.push(extra);
        let bytes = serde_json::to_vec(&manifest).unwrap();
        let result = validate_compatibility_fixtures(
            &bytes,
            CHEM.as_bytes(),
            GRN_EXAMPLES.as_bytes(),
            GRN_NOISE.as_bytes(),
        );
        assert_eq!(
            result,
            Err(ManifestValidationError::InvalidPinnedFile(
                "../outside.txt".into()
            ))
        );
    }

    #[test]
    fn duplicate_task_ids_are_rejected() {
        let row = serde_json::json!({"id":"duplicate"});
        let data = serde_json::to_vec(&vec![row.clone(), row]).unwrap();
        let mut manifest: CompatibilityManifestV0 = serde_json::from_str(MANIFEST).unwrap();
        let pin = manifest
            .files
            .iter_mut()
            .find(|item| item.path == "configs/noise_studies/chembench_llm_autoscilab_noise27.json")
            .unwrap();
        pin.git_blob_sha = git_blob_sha1(&data);
        let err = validate_fixture(
            "duplicate",
            &data,
            2,
            "configs/noise_studies/chembench_llm_autoscilab_noise27.json",
            &manifest,
        );
        assert_eq!(
            err,
            Err(ManifestValidationError::DuplicateTaskId {
                name: "duplicate".into(),
                id: "duplicate".into(),
            })
        );
    }
}
