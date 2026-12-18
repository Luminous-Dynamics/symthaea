#[path = "benchmark_registry.rs"]
pub mod benchmark_registry;
pub use benchmark_registry::*;

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};
    fn profile_bytes() -> &'static [u8] { include_bytes!("../fixtures/internal-synthetic-profile-v1.json") }
    fn profile() -> BenchmarkProfileV1 { serde_json::from_slice(profile_bytes()).unwrap() }
    fn run() -> BenchmarkRunV1 { serde_json::from_slice(include_bytes!("../fixtures/internal-synthetic-run-v1.json")).unwrap() }
    fn catalog() -> BenchmarkCatalogV1 { serde_json::from_slice(include_bytes!("../fixtures/catalog-v1.json")).unwrap() }
    fn profile_sha() -> String { Sha256::digest(profile_bytes()).iter().map(|b|format!("{b:02x}")).collect() }

    #[test] fn synthetic_profile_and_run_validate() { let p=profile(); let r=run(); assert_eq!(r.profile_sha256,profile_sha()); validate_profile_v1(&p).unwrap(); validate_run_v1(&p,&profile_sha(),&r).unwrap(); }
    #[test] fn wrong_profile_digest_rejects() { let p=profile();let mut r=run();r.profile_sha256="a".repeat(64);assert_eq!(validate_run_v1(&p,&profile_sha(),&r),Err(RegistryErrorV1::ProfileDigestMismatch)); }
    #[test] fn split_and_scorer_substitution_reject() { let p=profile();let mut r=run();r.split_sha256="a".repeat(64);assert_eq!(validate_run_v1(&p,&profile_sha(),&r),Err(RegistryErrorV1::ProfileMismatch("split_sha256")));let mut r=run();r.scorer_sha256="a".repeat(64);assert_eq!(validate_run_v1(&p,&profile_sha(),&r),Err(RegistryErrorV1::ProfileMismatch("scorer_sha256"))); }
    #[test] fn overrun_and_missing_measurement_reject() { let p=profile();let mut r=run();r.actual_resources.output_tokens=Some(513);assert_eq!(validate_run_v1(&p,&profile_sha(),&r),Err(RegistryErrorV1::ResourceOverrun("output_tokens")));let mut r=run();r.actual_resources.wall_time_ms=None;assert_eq!(validate_run_v1(&p,&profile_sha(),&r),Err(RegistryErrorV1::MissingResource("wall_time_ms"))); }
    #[test] fn timeout_retains_no_score() { let p=profile();let mut r=run();r.status=RunStatusV1::Timeout;r.score_artifact_sha256=None;r.failure_code=Some("deadline_exceeded".into());validate_run_v1(&p,&profile_sha(),&r).unwrap(); }
    #[test] fn rights_review_blocks_external_eval() { let mut p=profile();p.protocol_class=ProtocolClassV1::OfficialExternal;p.source.canonical_url=Some("https://example.invalid/benchmark".into());p.source.published_on=Some("2026-01-01".into());p.dataset.rights.status=RightsStatusV1::ReviewRequired;p.dataset.rights.permitted_purposes=vec![UsagePurposeV1::InternalFixtureValidation];assert_eq!(validate_run_v1(&p,&profile_sha(),&run()),Err(RegistryErrorV1::EvaluationNotPermitted)); }
    #[test] fn catalog_separates_products_from_scores() { let c=catalog();validate_catalog_v1(&c).unwrap();assert!(c.product_capability_comparators.iter().all(|p|p.score_comparability=="not_a_benchmark_score")); }
}
