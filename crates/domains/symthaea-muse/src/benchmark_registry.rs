// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
//! Versioned benchmark profiles, execution receipts and external comparator contracts.
//! Validation checks declared consistency; it does not authenticate external providers.

use serde::{Deserialize,Serialize};
use std::collections::BTreeSet;

pub const PROFILE_SCHEMA_V1:&str="mel-music-benchmark-profile-v1";
pub const RUN_SCHEMA_V1:&str="mel-music-benchmark-run-v1";
pub const CATALOG_SCHEMA_V1:&str="mel-music-benchmark-catalog-v1";

#[derive(Debug,Clone,Copy,PartialEq,Eq,Serialize,Deserialize)]
#[serde(rename_all="snake_case")]
pub enum ProtocolClassV1{OfficialExternal,ExternalExtension,InternalSynthetic}
#[derive(Debug,Clone,Copy,PartialEq,Eq,Serialize,Deserialize)]
#[serde(rename_all="snake_case")]
pub enum RightsStatusV1{ApprovedForEvaluation,EvaluationOnly,ReviewRequired,Unknown,InternalSyntheticOnly}
#[derive(Debug,Clone,Copy,PartialEq,Eq,Serialize,Deserialize)]
#[serde(rename_all="snake_case")]
pub enum UsagePurposeV1{Evaluation,InternalFixtureValidation,Training,PublicRedistribution,CommercialUse}
#[derive(Debug,Clone,Copy,PartialEq,Eq,Serialize,Deserialize)]
#[serde(rename_all="snake_case")]
pub enum MetricDirectionV1{HigherIsBetter,LowerIsBetter,TargetRange,DescriptiveOnly}
#[derive(Debug,Clone,Copy,PartialEq,Eq,Serialize,Deserialize)]
#[serde(rename_all="snake_case")]
pub enum ComparisonModeV1{MatchedCapabilityBudget,MatchedLatencyBudget,MatchedMonetaryBudget,ProtocolOnly}
#[derive(Debug,Clone,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceReferenceV1{pub title:String,pub canonical_url:Option<String>,pub published_on:Option<String>,pub retrieved_on:String}
#[derive(Debug,Clone,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RightsPolicyV1{pub status:RightsStatusV1,pub permitted_purposes:Vec<UsagePurposeV1>,pub manifest_sha256:String}
#[derive(Debug,Clone,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetContractV1{pub dataset_id:String,pub dataset_version:String,pub split_id:String,pub split_sha256:String,pub rights:RightsPolicyV1}
#[derive(Debug,Clone,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScorerIdentityV1{pub scorer_id:String,pub scorer_version:String,pub implementation_sha256:String}
#[derive(Debug,Clone,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetricDefinitionV1{pub metric_id:String,pub definition:String,pub unit:String,pub direction:MetricDirectionV1,pub denominator:String,pub official_native_metric:bool,pub native_metric_name:Option<String>}
#[derive(Debug,Clone,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceBudgetV1{pub max_model_calls:Option<u64>,pub max_tool_calls:Option<u64>,pub max_retry_calls:Option<u64>,pub max_input_audio_ms:Option<u64>,pub max_output_tokens:Option<u64>,pub max_wall_time_ms:Option<u64>}
#[derive(Debug,Clone,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComparisonContractV1{pub mode:ComparisonModeV1,pub preprocessing_sha256:String,pub prompt_policy_sha256:String,pub retry_policy_sha256:String}
#[derive(Debug,Clone,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClaimCeilingV1{pub allowed_claims:Vec<String>,pub prohibited_claims:Vec<String>}
#[derive(Debug,Clone,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkProfileV1{pub schema_version:String,pub benchmark_id:String,pub benchmark_version:String,pub profile_id:String,pub protocol_class:ProtocolClassV1,pub source:SourceReferenceV1,pub dataset:DatasetContractV1,pub scorer:ScorerIdentityV1,pub metrics:Vec<MetricDefinitionV1>,pub budget:ResourceBudgetV1,pub comparison:ComparisonContractV1,pub claim_ceiling:ClaimCeilingV1}
#[derive(Debug,Clone,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelIdentityV1{pub provider_class:String,pub model_id:String,pub model_version:String,pub adapter_sha256:String,pub configuration_sha256:String}
#[derive(Debug,Clone,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceObservationV1{pub model_calls:Option<u64>,pub tool_calls:Option<u64>,pub retry_calls:Option<u64>,pub input_audio_ms:Option<u64>,pub output_tokens:Option<u64>,pub wall_time_ms:Option<u64>}
#[derive(Debug,Clone,Copy,PartialEq,Eq,Serialize,Deserialize)]
#[serde(rename_all="snake_case")]
pub enum RunStatusV1{Completed,Timeout,ProviderError,ParseFailure,Abstained,Cancelled}
#[derive(Debug,Clone,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkRunV1{pub schema_version:String,pub run_id:String,pub profile_sha256:String,pub benchmark_id:String,pub benchmark_version:String,pub split_id:String,pub split_sha256:String,pub scorer_sha256:String,pub preprocessing_sha256:String,pub prompt_policy_sha256:String,pub retry_policy_sha256:String,pub model:ModelIdentityV1,pub actual_resources:ResourceObservationV1,pub status:RunStatusV1,pub output_artifact_sha256:Option<String>,pub score_artifact_sha256:Option<String>,pub failure_code:Option<String>}
#[derive(Debug,Clone,PartialEq,Eq)]
pub enum RegistryErrorV1{WrongProfileSchema,WrongRunSchema,WrongCatalogSchema,EmptyField(&'static str),InvalidDigest(&'static str),InvalidDate(&'static str),EmptyMetrics,DuplicateMetric(String),MissingNativeMetricName(String),InternalRightsMismatch,EvaluationNotPermitted,ProfileDigestMismatch,ProfileMismatch(&'static str),MissingResource(&'static str),ResourceOverrun(&'static str),InvalidRunDisposition}
impl std::fmt::Display for RegistryErrorV1{fn fmt(&self,f:&mut std::fmt::Formatter<'_>)->std::fmt::Result{write!(f,"{self:?}")}}
impl std::error::Error for RegistryErrorV1{}
fn nonempty(v:&str,f:&'static str)->Result<(),RegistryErrorV1>{if v.trim().is_empty(){Err(RegistryErrorV1::EmptyField(f))}else{Ok(())}}
fn valid_digest(v:&str)->bool{v.len()==64&&v.bytes().all(|b|b.is_ascii_digit()||(b'a'..=b'f').contains(&b))}
fn digest(v:&str,f:&'static str)->Result<(),RegistryErrorV1>{if valid_digest(v){Ok(())}else{Err(RegistryErrorV1::InvalidDigest(f))}}
fn valid_date(v:&str)->bool{let b=v.as_bytes();b.len()==10&&b[4]==b'-'&&b[7]==b'-'&&b.iter().enumerate().all(|(i,x)|i==4||i==7||x.is_ascii_digit())}
fn date(v:&str,f:&'static str)->Result<(),RegistryErrorV1>{if valid_date(v){Ok(())}else{Err(RegistryErrorV1::InvalidDate(f))}}

pub fn validate_profile_v1(p:&BenchmarkProfileV1)->Result<(),RegistryErrorV1>{
 if p.schema_version!=PROFILE_SCHEMA_V1{return Err(RegistryErrorV1::WrongProfileSchema);}
 for (v,f) in [(p.benchmark_id.as_str(),"benchmark_id"),(p.benchmark_version.as_str(),"benchmark_version"),(p.profile_id.as_str(),"profile_id"),(p.source.title.as_str(),"source.title"),(p.dataset.dataset_id.as_str(),"dataset.dataset_id"),(p.dataset.dataset_version.as_str(),"dataset.dataset_version"),(p.dataset.split_id.as_str(),"dataset.split_id"),(p.scorer.scorer_id.as_str(),"scorer.scorer_id"),(p.scorer.scorer_version.as_str(),"scorer.scorer_version")]{nonempty(v,f)?;}
 date(&p.source.retrieved_on,"source.retrieved_on")?;
 if p.protocol_class==ProtocolClassV1::OfficialExternal{nonempty(p.source.canonical_url.as_deref().unwrap_or(""),"source.canonical_url")?;date(p.source.published_on.as_deref().unwrap_or(""),"source.published_on")?;}
 digest(&p.dataset.split_sha256,"dataset.split_sha256")?;digest(&p.dataset.rights.manifest_sha256,"rights.manifest_sha256")?;digest(&p.scorer.implementation_sha256,"scorer.implementation_sha256")?;
 if p.protocol_class==ProtocolClassV1::InternalSynthetic&&p.dataset.rights.status!=RightsStatusV1::InternalSyntheticOnly{return Err(RegistryErrorV1::InternalRightsMismatch);}
 if p.metrics.is_empty(){return Err(RegistryErrorV1::EmptyMetrics);}
 let mut ids=BTreeSet::new();
 for m in &p.metrics{nonempty(&m.metric_id,"metric_id")?;nonempty(&m.definition,"metric.definition")?;nonempty(&m.unit,"metric.unit")?;nonempty(&m.denominator,"metric.denominator")?;if !ids.insert(m.metric_id.as_str()){return Err(RegistryErrorV1::DuplicateMetric(m.metric_id.clone()));}if m.official_native_metric&&m.native_metric_name.as_deref().unwrap_or("").is_empty(){return Err(RegistryErrorV1::MissingNativeMetricName(m.metric_id.clone()));}}
 if p.budget.max_model_calls.is_none()||p.budget.max_wall_time_ms.is_none(){return Err(RegistryErrorV1::EmptyField("required_model_and_wall_time_budget"));}
 if p.claim_ceiling.allowed_claims.is_empty()||p.claim_ceiling.prohibited_claims.is_empty(){return Err(RegistryErrorV1::EmptyField("claim_ceiling"));}
 digest(&p.comparison.preprocessing_sha256,"preprocessing_sha256")?;digest(&p.comparison.prompt_policy_sha256,"prompt_policy_sha256")?;digest(&p.comparison.retry_policy_sha256,"retry_policy_sha256")?;Ok(())
}
fn enforce(actual:Option<u64>,max:Option<u64>,field:&'static str)->Result<(),RegistryErrorV1>{if let Some(limit)=max{let value=actual.ok_or(RegistryErrorV1::MissingResource(field))?;if value>limit{return Err(RegistryErrorV1::ResourceOverrun(field));}}Ok(())}
pub fn validate_run_v1(p:&BenchmarkProfileV1,expected_profile_sha256:&str,r:&BenchmarkRunV1)->Result<(),RegistryErrorV1>{
 validate_profile_v1(p)?;if r.schema_version!=RUN_SCHEMA_V1{return Err(RegistryErrorV1::WrongRunSchema);}nonempty(&r.run_id,"run_id")?;
 for (v,f) in [(expected_profile_sha256,"expected_profile_sha256"),(r.profile_sha256.as_str(),"profile_sha256"),(r.split_sha256.as_str(),"split_sha256"),(r.scorer_sha256.as_str(),"scorer_sha256"),(r.preprocessing_sha256.as_str(),"preprocessing_sha256"),(r.prompt_policy_sha256.as_str(),"prompt_policy_sha256"),(r.retry_policy_sha256.as_str(),"retry_policy_sha256"),(r.model.adapter_sha256.as_str(),"adapter_sha256"),(r.model.configuration_sha256.as_str(),"configuration_sha256")]{digest(v,f)?;}
 if r.profile_sha256!=expected_profile_sha256{return Err(RegistryErrorV1::ProfileDigestMismatch);}
 for (a,b,f) in [(r.benchmark_id.as_str(),p.benchmark_id.as_str(),"benchmark_id"),(r.benchmark_version.as_str(),p.benchmark_version.as_str(),"benchmark_version"),(r.split_id.as_str(),p.dataset.split_id.as_str(),"split_id"),(r.split_sha256.as_str(),p.dataset.split_sha256.as_str(),"split_sha256"),(r.scorer_sha256.as_str(),p.scorer.implementation_sha256.as_str(),"scorer_sha256"),(r.preprocessing_sha256.as_str(),p.comparison.preprocessing_sha256.as_str(),"preprocessing_sha256"),(r.prompt_policy_sha256.as_str(),p.comparison.prompt_policy_sha256.as_str(),"prompt_policy_sha256"),(r.retry_policy_sha256.as_str(),p.comparison.retry_policy_sha256.as_str(),"retry_policy_sha256")]{if a!=b{return Err(RegistryErrorV1::ProfileMismatch(f));}}
 let eval_ok=p.dataset.rights.permitted_purposes.contains(&UsagePurposeV1::Evaluation);let fixture_ok=p.dataset.rights.permitted_purposes.contains(&UsagePurposeV1::InternalFixtureValidation);
 match p.protocol_class{ProtocolClassV1::InternalSynthetic if !fixture_ok=>return Err(RegistryErrorV1::EvaluationNotPermitted),ProtocolClassV1::OfficialExternal|ProtocolClassV1::ExternalExtension if p.dataset.rights.status!=RightsStatusV1::ApprovedForEvaluation||!eval_ok=>return Err(RegistryErrorV1::EvaluationNotPermitted),_=>{}}
 enforce(r.actual_resources.model_calls,p.budget.max_model_calls,"model_calls")?;enforce(r.actual_resources.tool_calls,p.budget.max_tool_calls,"tool_calls")?;enforce(r.actual_resources.retry_calls,p.budget.max_retry_calls,"retry_calls")?;enforce(r.actual_resources.input_audio_ms,p.budget.max_input_audio_ms,"input_audio_ms")?;enforce(r.actual_resources.output_tokens,p.budget.max_output_tokens,"output_tokens")?;enforce(r.actual_resources.wall_time_ms,p.budget.max_wall_time_ms,"wall_time_ms")?;
 match r.status{RunStatusV1::Completed=>{digest(r.output_artifact_sha256.as_deref().unwrap_or(""),"output_artifact_sha256")?;digest(r.score_artifact_sha256.as_deref().unwrap_or(""),"score_artifact_sha256")?;if r.failure_code.is_some(){return Err(RegistryErrorV1::InvalidRunDisposition);}},_=>{if r.score_artifact_sha256.is_some()||r.failure_code.as_deref().unwrap_or("").is_empty(){return Err(RegistryErrorV1::InvalidRunDisposition);}if let Some(v)=r.output_artifact_sha256.as_deref(){digest(v,"output_artifact_sha256")?;}}}
 Ok(())
}

#[derive(Debug,Clone,Copy,PartialEq,Eq,Serialize,Deserialize)]
#[serde(rename_all="snake_case")]
pub enum PublishedEvidenceStatusV1{PaperReported,MaintainerVerified,IndependentlyReproduced,ProtocolOnly}
#[derive(Debug,Clone,PartialEq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublishedMetricV1{pub metric_id:String,pub value:f64,pub unit:String,pub evidence_status:PublishedEvidenceStatusV1,pub sample_size:Option<u64>,pub note:String}
#[derive(Debug,Clone,PartialEq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExternalBenchmarkEntryV1{pub benchmark_id:String,pub title:String,pub published_on:String,pub canonical_url:String,pub task_family:String,pub protocol_notes:String,pub metrics:Vec<PublishedMetricV1>,pub comparability_warning:String}
#[derive(Debug,Clone,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProductCapabilityComparatorV1{pub product_id:String,pub product_name:String,pub publisher:String,pub announced_on:String,pub canonical_url:String,pub capabilities:Vec<String>,pub score_comparability:String}
#[derive(Debug,Clone,PartialEq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkCatalogV1{pub schema_version:String,pub updated_on:String,pub external_benchmarks:Vec<ExternalBenchmarkEntryV1>,pub product_capability_comparators:Vec<ProductCapabilityComparatorV1>}
pub fn validate_catalog_v1(c:&BenchmarkCatalogV1)->Result<(),RegistryErrorV1>{
 if c.schema_version!=CATALOG_SCHEMA_V1{return Err(RegistryErrorV1::WrongCatalogSchema);}date(&c.updated_on,"catalog.updated_on")?;let mut ids=BTreeSet::new();
 for b in &c.external_benchmarks{nonempty(&b.benchmark_id,"benchmark_id")?;if !ids.insert(b.benchmark_id.as_str()){return Err(RegistryErrorV1::DuplicateMetric(b.benchmark_id.clone()));}date(&b.published_on,"published_on")?;nonempty(&b.title,"benchmark.title")?;nonempty(&b.canonical_url,"benchmark.url")?;nonempty(&b.task_family,"task_family")?;nonempty(&b.protocol_notes,"protocol_notes")?;nonempty(&b.comparability_warning,"comparability_warning")?;for m in &b.metrics{nonempty(&m.metric_id,"metric_id")?;nonempty(&m.unit,"metric.unit")?;nonempty(&m.note,"metric.note")?;if !m.value.is_finite(){return Err(RegistryErrorV1::EmptyField("non_finite_metric"));}}}
 for p in &c.product_capability_comparators{nonempty(&p.product_id,"product_id")?;nonempty(&p.product_name,"product_name")?;date(&p.announced_on,"announced_on")?;nonempty(&p.canonical_url,"product.url")?;if p.score_comparability!="not_a_benchmark_score"{return Err(RegistryErrorV1::ProfileMismatch("product score comparability"));}if p.capabilities.is_empty(){return Err(RegistryErrorV1::EmptyMetrics);}}
 Ok(())
}