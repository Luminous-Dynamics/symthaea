#[path = "benchmark_registry.rs"]
pub mod benchmark_registry;

pub use benchmark_registry::*;

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn profile_bytes() -> &'static [u8] {
        include_bytes!("../fixtures/internal-synthetic-profile-v1.json")
    }

    fn profile() -> BenchmarkProfileV1 {
        serde_json::from_slice(profile_bytes()).unwrap()
    }

    fn run_fixture() -> BenchmarkRunV1 {
        serde_json::from_slice(include_bytes!("../fixtures/internal-synthetic-run-v1.json"))
            .unwrap()
    }

    fn catalog() -> BenchmarkCatalogV1 {
        serde_json::from_slice(include_bytes!("../fixtures/catalog-v1.json")).unwrap()
    }

    fn profile_sha() -> String {
        Sha256::digest(profile_bytes())
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    fn serialized_profile_sha(profile: &BenchmarkProfileV1) -> String {
        Sha256::digest(serde_json::to_vec(profile).unwrap())
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    #[test]
    fn synthetic_profile_and_run_validate() {
        let profile = profile();
        let run = run_fixture();
        assert_eq!(run.profile_sha256, profile_sha());
        validate_profile_v1(&profile).unwrap();
        validate_run_v1(&profile, &profile_sha(), &run).unwrap();
    }

    #[test]
    fn wrong_profile_digest_rejects() {
        let profile = profile();
        let mut run = run_fixture();
        run.profile_sha256 = "a".repeat(64);
        assert_eq!(
            validate_run_v1(&profile, &profile_sha(), &run),
            Err(RegistryErrorV1::ProfileDigestMismatch)
        );
    }

    #[test]
    fn split_and_scorer_substitution_reject() {
        let profile = profile();
        let mut run = run_fixture();
        run.split_sha256 = "a".repeat(64);
        assert_eq!(
            validate_run_v1(&profile, &profile_sha(), &run),
            Err(RegistryErrorV1::ProfileMismatch("split_sha256"))
        );

        let mut run = run_fixture();
        run.scorer_sha256 = "a".repeat(64);
        assert_eq!(
            validate_run_v1(&profile, &profile_sha(), &run),
            Err(RegistryErrorV1::ProfileMismatch("scorer_sha256"))
        );
    }

    #[test]
    fn resource_overrun_and_missing_observation_reject() {
        let profile = profile();
        let mut run = run_fixture();
        run.actual_resources.output_tokens = Some(513);
        assert_eq!(
            validate_run_v1(&profile, &profile_sha(), &run),
            Err(RegistryErrorV1::ResourceOverrun("output_tokens"))
        );

        let mut run = run_fixture();
        run.actual_resources.wall_time_ms = None;
        assert_eq!(
            validate_run_v1(&profile, &profile_sha(), &run),
            Err(RegistryErrorV1::MissingResource("wall_time_ms"))
        );
    }

    #[test]
    fn timeout_is_retained_without_a_score() {
        let profile = profile();
        let mut run = run_fixture();
        run.status = RunStatusV1::Timeout;
        run.score_artifact_sha256 = None;
        run.failure_code = Some("deadline_exceeded".into());
        validate_run_v1(&profile, &profile_sha(), &run).unwrap();
    }

    #[test]
    fn evaluation_only_rights_allow_only_the_evaluation_purpose() {
        let mut profile = profile();
        profile.protocol_class = ProtocolClassV1::ExternalExtension;
        profile.source.canonical_url = Some("https://example.invalid/benchmark".into());
        profile.source.published_on = Some("2026-01-01".into());
        profile.dataset.rights.status = RightsStatusV1::EvaluationOnly;
        profile.dataset.rights.permitted_purposes = vec![UsagePurposeV1::Evaluation];
        let mut run = run_fixture();
        let expected = serialized_profile_sha(&profile);
        run.profile_sha256 = expected.clone();
        validate_run_v1(&profile, &expected, &run).unwrap();

        profile.dataset.rights.permitted_purposes = vec![UsagePurposeV1::InternalFixtureValidation];
        let changed_profile_sha = serialized_profile_sha(&profile);
        run.profile_sha256 = changed_profile_sha.clone();
        assert_eq!(
            validate_run_v1(&profile, &changed_profile_sha, &run),
            Err(RegistryErrorV1::EvaluationNotPermitted)
        );
    }

    #[test]
    fn rights_review_blocks_external_evaluation() {
        let mut profile = profile();
        profile.protocol_class = ProtocolClassV1::OfficialExternal;
        profile.source.canonical_url = Some("https://example.invalid/benchmark".into());
        profile.source.published_on = Some("2026-01-01".into());
        profile.dataset.rights.status = RightsStatusV1::ReviewRequired;
        profile.dataset.rights.permitted_purposes = vec![UsagePurposeV1::InternalFixtureValidation];
        assert_eq!(
            validate_run_v1(&profile, &profile_sha(), &run_fixture()),
            Err(RegistryErrorV1::EvaluationNotPermitted)
        );
    }

    #[test]
    fn duplicate_rights_purposes_reject() {
        let mut profile = profile();
        profile.dataset.rights.permitted_purposes =
            vec![UsagePurposeV1::Evaluation, UsagePurposeV1::Evaluation];
        assert_eq!(
            validate_profile_v1(&profile),
            Err(RegistryErrorV1::DuplicateUsagePurpose)
        );
    }

    #[test]
    fn product_capabilities_are_not_numeric_benchmark_scores() {
        let catalog = catalog();
        validate_catalog_v1(&catalog).unwrap();
        assert!(
            catalog
                .product_capability_comparators
                .iter()
                .all(|product| product.score_comparability == "not_a_benchmark_score")
        );
    }

    #[test]
    fn duplicate_product_identity_rejects() {
        let mut catalog = catalog();
        let duplicate = catalog.product_capability_comparators[0].clone();
        catalog.product_capability_comparators.push(duplicate);
        assert_eq!(
            validate_catalog_v1(&catalog),
            Err(RegistryErrorV1::DuplicateProduct(
                catalog.product_capability_comparators[0].product_id.clone()
            ))
        );
    }

    #[test]
    fn impossible_calendar_date_rejects() {
        let mut catalog = catalog();
        catalog.updated_on = "2026-02-30".to_owned();
        assert_eq!(
            validate_catalog_v1(&catalog),
            Err(RegistryErrorV1::InvalidDate("catalog.updated_on"))
        );
    }
}
