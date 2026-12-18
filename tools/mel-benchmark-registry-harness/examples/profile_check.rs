use mel_benchmark_registry_harness::{validate_catalog_v1,validate_profile_v1,validate_run_v1,BenchmarkCatalogV1,BenchmarkProfileV1,BenchmarkRunV1};
use sha2::{Digest,Sha256};
use std::{error::Error,fs,path::PathBuf};
fn fixture(s:&str)->Result<Vec<u8>,Box<dyn Error>>{Ok(fs::read(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures").join(s))?)}
fn hash(b:&[u8])->String{Sha256::digest(b).iter().map(|x|format!("{x:02x}")).collect()}
fn main()->Result<(),Box<dyn Error>>{let pb=fixture("internal-synthetic-profile-v1.json")?;let p:BenchmarkProfileV1=serde_json::from_slice(&pb)?;validate_profile_v1(&p)?;let r:BenchmarkRunV1=serde_json::from_slice(&fixture("internal-synthetic-run-v1.json")?)?;validate_run_v1(&p,&hash(&pb),&r)?;let c:BenchmarkCatalogV1=serde_json::from_slice(&fixture("catalog-v1.json")?)?;validate_catalog_v1(&c)?;println!("profile={} run={} benchmarks={} products={}",p.profile_id,r.run_id,c.external_benchmarks.len(),c.product_capability_comparators.len());Ok(())}
