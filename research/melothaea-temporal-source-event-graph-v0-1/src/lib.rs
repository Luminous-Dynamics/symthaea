#![forbid(unsafe_code)]

//! Evaluator for temporal source/event hypergraphs.
//!
//! V0.1 uses sample-time support IoU for component/event matching. Frequency
//! support is validated against Nyquist but is not yet part of the score.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

const MAX_NODES: usize = 10_000;
const MAX_SAFE_JSON_INTEGER: u64 = 9_007_199_254_740_991;
const MATCH_IOU: f64 = 0.5;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bundle {
    pub schema_version: String,
    pub case: Case,
    pub prediction: Prediction,
    pub reference: Reference,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub schema_version: String,
    pub benchmark_id: String,
    pub benchmark_version: String,
    pub case_id: String,
    pub split: Split,
    pub source_audio_sha256: String,
    pub sample_rate_hz: u32,
    pub channel_count: u16,
    pub sample_count: u64,
    pub rights_manifest_sha256: String,
    pub authorized_evidence_manifest_sha256: String,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Split { Train, Development, Test }
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Prediction {
    pub schema_version: String,
    pub case_id: String,
    pub source_audio_sha256: String,
    pub model_identity_sha256: String,
    pub analysis_manifest_sha256: String,
    pub graph: Graph,
    pub completion: Completion,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reference {
    pub schema_version: String,
    pub case_id: String,
    pub source_audio_sha256: String,
    pub annotation_manifest_sha256: String,
    pub graph: Graph,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Completion { Complete, Partial, Abstained }
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Graph {
    pub sources: Vec<Source>,
    pub components: Vec<Component>,
    pub events: Vec<Event>,
    pub relations: Vec<Relation>,
    pub identifiability: Vec<Identifiability>,
    #[serde(default)]
    pub intervention_receipt_sha256: Vec<String>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Source { pub source_id: String }
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Component {
    pub component_id: String,
    pub support: Vec<Support>,
    pub disposition: Disposition,
    #[serde(default)]
    pub confidence: Option<f64>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Event {
    pub event_id: String,
    #[serde(default)]
    pub event_kind: Option<String>,
    pub support: Vec<Support>,
    pub disposition: Disposition,
    #[serde(default)]
    pub confidence: Option<f64>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Support {
    pub start_sample: u64,
    pub end_sample: u64,
    #[serde(default)]
    pub low_frequency_hz: Option<f64>,
    #[serde(default)]
    pub high_frequency_hz: Option<f64>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Disposition { Asserted, Ambiguous, NotEstimable, Unsupported }
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Relation {
    pub relation_id: String,
    pub kind: RelationKind,
    pub subject_id: String,
    pub object_id: String,
    #[serde(default)]
    pub supporting_component_ids: Vec<String>,
    pub disposition: Disposition,
    #[serde(default)]
    pub confidence: Option<f64>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelationKind {
    SourceContributesToComponent,
    ComponentParticipatesInEvent,
    SourceContributesToEvent,
    EventContinuesEvent,
    SourceSameAsSource,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Identifiability {
    pub claim_id: String,
    pub target_kind: TargetKind,
    pub target_id: String,
    pub status: IdentifiabilityStatus,
    pub alternative_hypothesis_count: u32,
    #[serde(default)]
    pub evidence_receipt_sha256: Option<String>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetKind { Source, Component, Event, Relation }
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IdentifiabilityStatus {
    Unique, PartiallyIdentified, NonIdentifiable, NotEstimable, OutOfDomain,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ErrorKind {
    Schema(&'static str), Identifier(&'static str), Digest(&'static str),
    Duplicate(&'static str), Clock, SourceBinding, Support, OutOfBounds,
    Confidence, Endpoint, Hyperedge, IdentifiabilityTarget, IdentifiabilityCount,
}
impl fmt::Display for ErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Schema(x) => write!(f, "invalid schema/identity: {x}"),
            Self::Identifier(x) => write!(f, "{x} must not be empty"),
            Self::Digest(x) => write!(f, "{x} must be lowercase SHA-256"),
            Self::Duplicate(x) => write!(f, "duplicate {x}"),
            Self::Clock => write!(f, "sample clock values must be positive"),
            Self::SourceBinding => write!(f, "case/prediction/reference source bindings differ"),
            Self::Support => write!(f, "invalid sample or frequency support"),
            Self::OutOfBounds => write!(f, "sample support exceeds source clock"),
            Self::Confidence => write!(f, "asserted confidence must be finite and in [0, 1]"),
            Self::Endpoint => write!(f, "relation endpoint has the wrong type or is absent"),
            Self::Hyperedge => write!(f, "source-event hyperedge lacks component witnesses"),
            Self::IdentifiabilityTarget => write!(f, "identifiability target is absent"),
            Self::IdentifiabilityCount => write!(f, "identifiability status/count disagree"),
        }
    }
}
impl Error for ErrorKind {}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Counts {
    pub predicted: usize, pub reference: usize, pub matched: usize,
    pub precision: Option<f64>, pub recall: Option<f64>, pub f1: Option<f64>,
}
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Edges {
    pub predicted: usize, pub reference: usize, pub true_positive: usize,
    pub false_positive: usize, pub false_negative: usize,
    pub precision: Option<f64>, pub recall: Option<f64>, pub f1: Option<f64>,
}
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct IdentifiabilityMetrics {
    pub matched_claims: usize, pub exact_status_matches: usize,
    pub false_unique_decisions: usize, pub status_accuracy: Option<f64>,
}
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Report {
    pub schema_version: String,
    pub case_id: String,
    pub source_audio_sha256: String,
    pub component_discovery: Counts,
    pub event_discovery: Counts,
    pub source_association: Counts,
    pub ambiguous_component_match_candidates: usize,
    pub ambiguous_event_match_candidates: usize,
    pub ambiguous_source_match_candidates: usize,
    pub all_relation_edges: Edges,
    pub event_composition_edges: Edges,
    pub event_continuation_edges: Edges,
    pub identifiability: IdentifiabilityMetrics,
    pub prediction_completion: Completion,
    pub matching_iou_threshold: f64,
    pub matching_note: String,
}

fn nonempty(s: &str, field: &'static str) -> Result<(), ErrorKind> {
    if s.trim().is_empty() { Err(ErrorKind::Identifier(field)) } else { Ok(()) }
}
fn is_digest(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn check_digest(s: &str, field: &'static str) -> Result<(), ErrorKind> {
    if is_digest(s) { Ok(()) } else { Err(ErrorKind::Digest(field)) }
}
fn check_confidence(c: Option<f64>, d: Disposition) -> Result<(), ErrorKind> {
    if let Some(v) = c {
        if !v.is_finite() || !(0.0..=1.0).contains(&v) { return Err(ErrorKind::Confidence); }
    } else if d == Disposition::Asserted {
        return Err(ErrorKind::Confidence);
    }
    Ok(())
}
fn unique<'a>(ids: impl IntoIterator<Item=&'a str>, field: &'static str) -> Result<BTreeSet<&'a str>, ErrorKind> {
    let mut out = BTreeSet::new();
    for id in ids {
        nonempty(id, field)?;
        if !out.insert(id) { return Err(ErrorKind::Duplicate(field)); }
    }
    Ok(out)
}
fn validate_support(support: &[Support], samples: u64, rate: u32) -> Result<(), ErrorKind> {
    if support.is_empty() { return Err(ErrorKind::Support); }
    let nyquist = f64::from(rate) / 2.0;
    for s in support {
        if s.start_sample >= s.end_sample { return Err(ErrorKind::Support); }
        if s.end_sample > samples { return Err(ErrorKind::OutOfBounds); }
        match (s.low_frequency_hz, s.high_frequency_hz) {
            (None, None) => {}
            (Some(lo), Some(hi)) if lo.is_finite() && hi.is_finite()
                && lo > 0.0 && hi > lo && hi <= nyquist => {}
            _ => return Err(ErrorKind::Support),
        }
    }
    Ok(())
}
fn validate_graph(g: &Graph, case: &Case) -> Result<(), ErrorKind> {
    if g.sources.len() + g.components.len() + g.events.len() > MAX_NODES {
        return Err(ErrorKind::Schema("node limit"));
    }
    let sources = unique(g.sources.iter().map(|x| x.source_id.as_str()), "source_id")?;
    let components = unique(g.components.iter().map(|x| x.component_id.as_str()), "component_id")?;
    let events = unique(g.events.iter().map(|x| x.event_id.as_str()), "event_id")?;
    let mut all = sources.clone();
    for id in components.iter().chain(events.iter()) {
        if !all.insert(id) { return Err(ErrorKind::Duplicate("global node id")); }
    }
    for c in &g.components {
        validate_support(&c.support, case.sample_count, case.sample_rate_hz)?;
        check_confidence(c.confidence, c.disposition)?;
    }
    for e in &g.events {
        validate_support(&e.support, case.sample_count, case.sample_rate_hz)?;
        check_confidence(e.confidence, e.disposition)?;
        if let Some(k) = &e.event_kind { nonempty(k, "event_kind")?; }
    }
    unique(
        g.relations.iter().map(|x| x.relation_id.as_str()),
        "relation_id",
    )?;
    let mut asserted_edges = BTreeSet::new();
    let mut source_component = BTreeSet::new();
    let mut component_event = BTreeSet::new();
    for r in &g.relations {
        check_confidence(r.confidence, r.disposition)?;
        unique(
            r.supporting_component_ids.iter().map(String::as_str),
            "supporting_component_id",
        )?;
        if r.disposition == Disposition::Asserted && !asserted_edges.insert(edge_key(r)) {
            return Err(ErrorKind::Duplicate("relation assertion"));
        }
        if r.kind != RelationKind::SourceContributesToEvent && !r.supporting_component_ids.is_empty() {
            return Err(ErrorKind::Hyperedge);
        }
        let valid = match r.kind {
            RelationKind::SourceContributesToComponent => sources.contains(r.subject_id.as_str()) && components.contains(r.object_id.as_str()),
            RelationKind::ComponentParticipatesInEvent => components.contains(r.subject_id.as_str()) && events.contains(r.object_id.as_str()),
            RelationKind::SourceContributesToEvent => sources.contains(r.subject_id.as_str()) && events.contains(r.object_id.as_str()) && !r.supporting_component_ids.is_empty(),
            RelationKind::EventContinuesEvent => events.contains(r.subject_id.as_str()) && events.contains(r.object_id.as_str()) && r.subject_id != r.object_id,
            RelationKind::SourceSameAsSource => sources.contains(r.subject_id.as_str()) && sources.contains(r.object_id.as_str()) && r.subject_id != r.object_id,
        };
        if !valid { return Err(ErrorKind::Endpoint); }
        if r.disposition == Disposition::Asserted {
            match r.kind {
                RelationKind::SourceContributesToComponent => { source_component.insert((r.subject_id.as_str(), r.object_id.as_str())); }
                RelationKind::ComponentParticipatesInEvent => { component_event.insert((r.subject_id.as_str(), r.object_id.as_str())); }
                _ => {}
            }
        }
    }
    for r in g.relations.iter().filter(|x| x.kind == RelationKind::SourceContributesToEvent && x.disposition == Disposition::Asserted) {
        for c in &r.supporting_component_ids {
            if !components.contains(c.as_str()) || !source_component.contains(&(r.subject_id.as_str(), c.as_str()))
                || !component_event.contains(&(c.as_str(), r.object_id.as_str())) {
                return Err(ErrorKind::Hyperedge);
            }
        }
    }
    let relation_ids: BTreeSet<&str> = g.relations.iter().map(|x| x.relation_id.as_str()).collect();
    let mut claim_ids = BTreeSet::new();
    for claim in &g.identifiability {
        nonempty(&claim.claim_id, "claim_id")?;
        nonempty(&claim.target_id, "target_id")?;
        if !claim_ids.insert(claim.claim_id.as_str()) { return Err(ErrorKind::Duplicate("claim_id")); }
        let exists = match claim.target_kind {
            TargetKind::Source => sources.contains(claim.target_id.as_str()),
            TargetKind::Component => components.contains(claim.target_id.as_str()),
            TargetKind::Event => events.contains(claim.target_id.as_str()),
            TargetKind::Relation => relation_ids.contains(claim.target_id.as_str()),
        };
        if !exists { return Err(ErrorKind::IdentifiabilityTarget); }
        match claim.status {
            IdentifiabilityStatus::Unique if claim.alternative_hypothesis_count != 0 => return Err(ErrorKind::IdentifiabilityCount),
            IdentifiabilityStatus::NonIdentifiable | IdentifiabilityStatus::PartiallyIdentified
                if claim.alternative_hypothesis_count == 0 => return Err(ErrorKind::IdentifiabilityCount),
            _ => {}
        }
        if let Some(d) = &claim.evidence_receipt_sha256 { check_digest(d, "evidence_receipt")?; }
    }
    for d in &g.intervention_receipt_sha256 { check_digest(d, "intervention_receipt")?; }
    Ok(())
}
fn validate(b: &Bundle) -> Result<(), ErrorKind> {
    if b.schema_version != "mel-hear-017-temporal-source-event-graph-v0.1" { return Err(ErrorKind::Schema("bundle")); }
    if b.case.schema_version != "mel-hear-017-case-v0.1" || b.case.benchmark_id != "MEL-HEAR-017" { return Err(ErrorKind::Schema("case")); }
    if b.prediction.schema_version != "mel-hear-017-prediction-v0.1" { return Err(ErrorKind::Schema("prediction")); }
    if b.reference.schema_version != "mel-hear-017-reference-v0.1" { return Err(ErrorKind::Schema("reference")); }
    if b.case.sample_rate_hz == 0 || b.case.channel_count == 0 || b.case.sample_count == 0 || b.case.sample_count > MAX_SAFE_JSON_INTEGER { return Err(ErrorKind::Clock); }
    nonempty(&b.case.case_id, "case_id")?;
    nonempty(&b.case.benchmark_version, "benchmark_version")?;
    for (value, field) in [
        (&b.case.source_audio_sha256, "source_audio"),
        (&b.case.rights_manifest_sha256, "rights_manifest"),
        (&b.case.authorized_evidence_manifest_sha256, "authorized_evidence_manifest"),
        (&b.prediction.model_identity_sha256, "model_identity"),
        (&b.prediction.analysis_manifest_sha256, "analysis_manifest"),
        (&b.reference.annotation_manifest_sha256, "annotation_manifest"),
    ] { check_digest(value, field)?; }
    if b.prediction.case_id != b.case.case_id || b.reference.case_id != b.case.case_id
        || b.prediction.source_audio_sha256 != b.case.source_audio_sha256
        || b.reference.source_audio_sha256 != b.case.source_audio_sha256 {
        return Err(ErrorKind::SourceBinding);
    }
    validate_graph(&b.prediction.graph, &b.case)?;
    validate_graph(&b.reference.graph, &b.case)?;
    Ok(())
}

fn union_intervals(s: &[Support]) -> Vec<(u64,u64)> {
    let mut v: Vec<_> = s.iter().map(|x| (x.start_sample,x.end_sample)).collect();
    v.sort_unstable();
    let mut out: Vec<(u64,u64)> = Vec::new();
    for (a,b) in v {
        if let Some(last) = out.last_mut() {
            if a <= last.1 { last.1 = last.1.max(b); continue; }
        }
        out.push((a,b));
    }
    out
}
fn iou(a: &[Support], b: &[Support]) -> f64 {
    let a = union_intervals(a); let b = union_intervals(b);
    let la: u128 = a.iter().map(|(x,y)| u128::from(y-x)).sum();
    let lb: u128 = b.iter().map(|(x,y)| u128::from(y-x)).sum();
    if la == 0 || lb == 0 { return 0.0; }
    let (mut i,mut j,mut intersection) = (0,0,0_u128);
    while i<a.len() && j<b.len() {
        let lo=a[i].0.max(b[j].0); let hi=a[i].1.min(b[j].1);
        if hi>lo { intersection += u128::from(hi-lo); }
        if a[i].1 < b[j].1 { i+=1; } else { j+=1; }
    }
    let un=la+lb-intersection;
    if un==0 { 0.0 } else { intersection as f64 / un as f64 }
}

#[allow(clippy::needless_range_loop)]
fn assignment(w: &[Vec<f64>]) -> Vec<Option<usize>> {
    let rows=w.len(); let cols=w.first().map_or(0,Vec::len);
    if rows==0 { return Vec::new(); }
    let n=rows.max(cols); let mut u=vec![0.0;n+1]; let mut v=vec![0.0;n+1];
    let mut p=vec![0usize;n+1]; let mut way=vec![0usize;n+1];
    for i in 1..=n {
        p[0]=i; let mut j0=0; let mut minv=vec![f64::INFINITY;n+1]; let mut used=vec![false;n+1];
        loop {
            used[j0]=true; let i0=p[j0]; let mut delta=f64::INFINITY; let mut j1=0;
            for j in 1..=n {
                if !used[j] {
                    let weight=if i0<=rows && j<=cols { w[i0-1][j-1] } else { 0.0 };
                    let cur=-weight-u[i0]-v[j];
                    if cur<minv[j] { minv[j]=cur; way[j]=j0; }
                    if minv[j]<delta { delta=minv[j]; j1=j; }
                }
            }
            for j in 0..=n {
                if used[j] { u[p[j]]+=delta; v[j]-=delta; } else { minv[j]-=delta; }
            }
            j0=j1; if p[j0]==0 { break; }
        }
        loop { let j1=way[j0]; p[j0]=p[j1]; j0=j1; if j0==0 { break; } }
    }
    let mut out=vec![None;rows];
    for j in 1..=n { let i=p[j]; if i>0 && i<=rows && j<=cols { out[i-1]=Some(j-1); } }
    out
}
#[allow(clippy::needless_range_loop)]
fn stable_assignment(weights: &[Vec<f64>]) -> (Vec<Option<usize>>, usize) {
    let assignment = assignment(weights);
    let rows = weights.len();
    let mut accepted = vec![None; rows];
    let mut ambiguous = 0;
    const EPSILON: f64 = 1e-12;

    for row in 0..rows {
        let row_best = weights[row].iter().copied().fold(0.0_f64, f64::max);
        if row_best < MATCH_IOU {
            continue;
        }
        let row_ties = weights[row]
            .iter()
            .filter(|value| (**value - row_best).abs() <= EPSILON)
            .count();

        if let Some(column) = assignment[row] {
            let column_best = weights
                .iter()
                .map(|other_row| other_row[column])
                .fold(0.0_f64, f64::max);
            let column_ties = weights
                .iter()
                .filter(|other_row| (other_row[column] - column_best).abs() <= EPSILON)
                .count();
            let score = weights[row][column];
            if score >= MATCH_IOU
                && row_ties == 1
                && column_ties == 1
                && (score - row_best).abs() <= EPSILON
                && (score - column_best).abs() <= EPSILON
            {
                accepted[row] = Some(column);
            } else {
                ambiguous += 1;
            }
        } else {
            ambiguous += 1;
        }
    }
    (accepted, ambiguous)
}

fn match_nodes(
    left: &[(String, Vec<Support>, Option<String>)],
    right: &[(String, Vec<Support>, Option<String>)],
    match_kind: bool,
) -> (BTreeMap<String, String>, usize) {
    let mut left = left.to_vec();
    let mut right = right.to_vec();
    left.sort_by(|a, b| a.0.cmp(&b.0));
    right.sort_by(|a, b| a.0.cmp(&b.0));
    let weights: Vec<Vec<f64>> = left
        .iter()
        .map(|a| {
            right
                .iter()
                .map(|b| {
                    if match_kind && a.2.is_some() && b.2.is_some() && a.2 != b.2 {
                        0.0
                    } else {
                        iou(&a.1, &b.1)
                    }
                })
                .collect()
        })
        .collect();
    let (assignment, ambiguous) = stable_assignment(&weights);
    let mut out = BTreeMap::new();
    for (i, j) in assignment.into_iter().enumerate() {
        if let Some(j) = j {
            out.insert(left[i].0.clone(), right[j].0.clone());
        }
    }
    (out, ambiguous)
}

fn component_map(p: &Graph, r: &Graph) -> (BTreeMap<String, String>, usize) {
    let left: Vec<_> = p.components.iter()
        .map(|x| (x.component_id.clone(), x.support.clone(), None)).collect();
    let right: Vec<_> = r.components.iter()
        .map(|x| (x.component_id.clone(), x.support.clone(), None)).collect();
    match_nodes(&left, &right, false)
}

fn event_map(p: &Graph, r: &Graph) -> (BTreeMap<String, String>, usize) {
    let left: Vec<_> = p.events.iter()
        .map(|x| (x.event_id.clone(), x.support.clone(), x.event_kind.clone())).collect();
    let right: Vec<_> = r.events.iter()
        .map(|x| (x.event_id.clone(), x.support.clone(), x.event_kind.clone())).collect();
    match_nodes(&left, &right, true)
}
fn source_map(p:&Graph,r:&Graph,cm:&BTreeMap<String,String>)->(BTreeMap<String,String>,usize) {
    let mut ps:BTreeMap<String,BTreeSet<String>>=p.sources.iter().map(|x|(x.source_id.clone(),BTreeSet::new())).collect();
    let mut rs:BTreeMap<String,BTreeSet<String>>=r.sources.iter().map(|x|(x.source_id.clone(),BTreeSet::new())).collect();
    for e in p.relations.iter().filter(|x|x.kind==RelationKind::SourceContributesToComponent && x.disposition==Disposition::Asserted) {
        if let Some(c)=cm.get(&e.object_id) { ps.entry(e.subject_id.clone()).or_default().insert(c.clone()); }
    }
    for e in r.relations.iter().filter(|x|x.kind==RelationKind::SourceContributesToComponent && x.disposition==Disposition::Asserted) {
        rs.entry(e.subject_id.clone()).or_default().insert(e.object_id.clone());
    }
    let pl:Vec<_>=ps.keys().cloned().collect(); let rr:Vec<_>=rs.keys().cloned().collect();
    let w:Vec<Vec<f64>>=pl.iter().map(|a|rr.iter().map(|b|{
        let x=&ps[a];let y=&rs[b];let un=x.union(y).count(); if un==0 {0.0} else {x.intersection(y).count() as f64/un as f64}
    }).collect()).collect();
    let (chosen, ambiguous) = stable_assignment(&w);
    let mut out = BTreeMap::new();
    for (i, j) in chosen.into_iter().enumerate() {
        if let Some(j) = j {
            out.insert(pl[i].clone(), rr[j].clone());
        }
    }
    (out, ambiguous)
}
type EdgeKey=(RelationKind,String,String,Vec<String>);
fn edge_key(r: &Relation) -> EdgeKey {
    let mut subject = r.subject_id.clone();
    let mut object = r.object_id.clone();
    if r.kind == RelationKind::SourceSameAsSource && subject > object {
        std::mem::swap(&mut subject, &mut object);
    }
    let mut support = r.supporting_component_ids.clone();
    support.sort();
    (r.kind, subject, object, support)
}
fn mapped_edge(r:&Relation,cm:&BTreeMap<String,String>,em:&BTreeMap<String,String>,sm:&BTreeMap<String,String>)->Option<EdgeKey>{
    let subject=match r.kind {
        RelationKind::SourceContributesToComponent|RelationKind::SourceContributesToEvent|RelationKind::SourceSameAsSource=>sm.get(&r.subject_id)?.clone(),
        RelationKind::ComponentParticipatesInEvent=>cm.get(&r.subject_id)?.clone(),
        RelationKind::EventContinuesEvent=>em.get(&r.subject_id)?.clone(),
    };
    let object=match r.kind {
        RelationKind::SourceContributesToComponent=>cm.get(&r.object_id)?.clone(),
        RelationKind::ComponentParticipatesInEvent|RelationKind::SourceContributesToEvent|RelationKind::EventContinuesEvent=>em.get(&r.object_id)?.clone(),
        RelationKind::SourceSameAsSource=>sm.get(&r.object_id)?.clone(),
    };
    let mut subject = subject;
    let mut object = object;
    if r.kind == RelationKind::SourceSameAsSource && subject > object {
        std::mem::swap(&mut subject, &mut object);
    }
    let mut support = Vec::new();
    for component in &r.supporting_component_ids {
        support.push(cm.get(component)?.clone());
    }
    support.sort();
    Some((r.kind, subject, object, support))
}
fn counts(p:usize,r:usize,m:usize)->Counts {
    let precision=(p>0).then_some(m as f64/p as f64);let recall=(r>0).then_some(m as f64/r as f64);
    let f1=match(precision,recall){(Some(a),Some(b)) if a+b>0.0=>Some(2.0*a*b/(a+b)),(Some(_),Some(_))=>Some(0.0),_=>None};
    Counts{predicted:p,reference:r,matched:m,precision,recall,f1}
}
fn edge_scores(p:&Graph,r:&Graph,cm:&BTreeMap<String,String>,em:&BTreeMap<String,String>,sm:&BTreeMap<String,String>,select:impl Fn(RelationKind)->bool)->Edges {
    let reference:BTreeSet<_>=r.relations.iter().filter(|x|x.disposition==Disposition::Asserted&&select(x.kind)).map(edge_key).collect();
    let predicted:Vec<_>=p.relations.iter().filter(|x|x.disposition==Disposition::Asserted&&select(x.kind)).collect();
    let tp=predicted.iter().filter(|x|mapped_edge(x,cm,em,sm).is_some_and(|k|reference.contains(&k))).count();
    let n=predicted.len();let m=reference.len();let fp=n.saturating_sub(tp);let fn_=m.saturating_sub(tp);
    let precision=(n>0).then_some(tp as f64/n as f64);let recall=(m>0).then_some(tp as f64/m as f64);
    let f1=match(precision,recall){(Some(a),Some(b)) if a+b>0.0=>Some(2.0*a*b/(a+b)),(Some(_),Some(_))=>Some(0.0),_=>None};
    Edges{predicted:n,reference:m,true_positive:tp,false_positive:fp,false_negative:fn_,precision,recall,f1}
}
fn identifiability_scores(p:&Graph,r:&Graph,cm:&BTreeMap<String,String>,em:&BTreeMap<String,String>,sm:&BTreeMap<String,String>)->IdentifiabilityMetrics {
    let rclaims:BTreeMap<_,_>=r.identifiability.iter().map(|x|((x.target_kind,x.target_id.as_str()),x)).collect();
    let relation_map:BTreeMap<_,_>=p.relations.iter().filter_map(|x|mapped_edge(x,cm,em,sm).and_then(|k|{
        r.relations.iter().find(|y|edge_key(y)==k).map(|y|(x.relation_id.as_str(),y.relation_id.as_str()))
    })).collect();
    let mut matched=0;let mut exact=0;let mut false_unique=0;
    for c in &p.identifiability {
        let target = match c.target_kind {
            TargetKind::Source => sm.get(&c.target_id).map(String::as_str),
            TargetKind::Component => cm.get(&c.target_id).map(String::as_str),
            TargetKind::Event => em.get(&c.target_id).map(String::as_str),
            TargetKind::Relation => relation_map.get(c.target_id.as_str()).copied(),
        };
        if let Some(target)=target {
            if let Some(rc)=rclaims.get(&(c.target_kind,target.as_str())) {
                matched+=1;
                if c.status==rc.status && c.alternative_hypothesis_count==rc.alternative_hypothesis_count {exact+=1;}
                if c.status==IdentifiabilityStatus::Unique && rc.status!=IdentifiabilityStatus::Unique {false_unique+=1;}
            }
        }
    }
    IdentifiabilityMetrics{matched_claims:matched,exact_status_matches:exact,false_unique_decisions:false_unique,status_accuracy:(matched>0).then_some(exact as f64/matched as f64)}
}
/// Validates provenance/graph integrity, then scores source/event structure.
/// The reference record is evaluator-only; never pass it to a model.
pub fn evaluate(b:&Bundle)->Result<Report,ErrorKind>{
    validate(b)?;
    let p = &b.prediction.graph;
    let r = &b.reference.graph;
    let (cm, ambiguous_components) = component_map(p, r);
    let (em, ambiguous_events) = event_map(p, r);
    let (sm, ambiguous_sources) = source_map(p, r, &cm);
    Ok(Report{
        schema_version:"mel-hear-017-evaluation-report-v0.1".to_owned(),
        case_id:b.case.case_id.clone(),source_audio_sha256:b.case.source_audio_sha256.clone(),
        component_discovery:counts(p.components.len(),r.components.len(),cm.len()),
        event_discovery:counts(p.events.len(),r.events.len(),em.len()),
        source_association: counts(p.sources.len(), r.sources.len(), sm.len()),
        ambiguous_component_match_candidates: ambiguous_components,
        ambiguous_event_match_candidates: ambiguous_events,
        ambiguous_source_match_candidates: ambiguous_sources,
        all_relation_edges: edge_scores(p, r, &cm, &em, &sm, |_| true),
        event_composition_edges:edge_scores(p,r,&cm,&em,&sm,|k|matches!(k,RelationKind::ComponentParticipatesInEvent|RelationKind::SourceContributesToEvent)),
        event_continuation_edges:edge_scores(p,r,&cm,&em,&sm,|k|k==RelationKind::EventContinuesEvent),
        identifiability:identifiability_scores(p,r,&cm,&em,&sm),
        prediction_completion:b.prediction.completion,matching_iou_threshold:MATCH_IOU,
        matching_note:"Mutual unique-best maximum-weight matching on sample-time support IoU; ambiguous correspondences are counted and left unmatched. Frequency support is validated but not scored in v0.1.".to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    fn fixture()->Bundle{serde_json::from_str(include_str!("../../../benchmarks/mel/fixtures/mel-hear-017-overlapping-chord-v0-1.json")).expect("fixture parses")}
    #[test] fn known_answer_overlapping_scene_scores_one(){
        let r=evaluate(&fixture()).unwrap();
        assert_eq!(r.component_discovery.matched,3);assert_eq!(r.event_discovery.matched,2);
        assert_eq!(r.source_association.matched,2);assert_eq!(r.all_relation_edges.f1,Some(1.0));
        assert_eq!(r.event_composition_edges.f1,Some(1.0));assert_eq!(r.identifiability.status_accuracy,Some(1.0));
    }
    #[test] fn source_substitution_rejects(){
        let mut b=fixture();b.prediction.source_audio_sha256="ff".repeat(32);
        assert_eq!(evaluate(&b),Err(ErrorKind::SourceBinding));
    }
    #[test] fn wrong_relation_node_type_rejects(){
        let mut b=fixture();b.prediction.graph.relations[0].object_id="pred-event-chord".into();
        assert_eq!(evaluate(&b),Err(ErrorKind::Endpoint));
    }
    #[test] fn hyperedge_requires_component_path_witnesses(){
        let mut b=fixture();b.prediction.graph.relations.retain(|x|x.relation_id!="p-r1");
        assert_eq!(evaluate(&b),Err(ErrorKind::Hyperedge));
    }
    #[test] fn sample_support_must_fit_source_clock(){
        let mut b=fixture();b.prediction.graph.events[0].support[0].end_sample=48_001;
        assert_eq!(evaluate(&b),Err(ErrorKind::OutOfBounds));
    }
    #[test] fn nonidentifiable_reference_flags_false_unique(){
        let mut b=fixture();b.reference.graph.identifiability[0].status=IdentifiabilityStatus::NonIdentifiable;
        b.reference.graph.identifiability[0].alternative_hypothesis_count=2;
        let r=evaluate(&b).unwrap();assert_eq!(r.identifiability.false_unique_decisions,1);
        assert_eq!(r.identifiability.status_accuracy,Some(0.0));
    }
    #[test] fn renaming_prediction_nodes_preserves_scores(){
        let mut b=fixture();
        let rename=|s:&str|match s{
            "pred-source-a"=>"z-source".to_owned(),"pred-source-b"=>"a-source".to_owned(),
            "pred-component-1"=>"z-component".to_owned(),"pred-component-2"=>"a-component".to_owned(),
            "pred-component-3"=>"m-component".to_owned(),"pred-event-chord"=>"z-event".to_owned(),
            "pred-event-tail"=>"a-event".to_owned(),_=>s.to_owned()};
        for x in &mut b.prediction.graph.sources{x.source_id=rename(&x.source_id);}
        for x in &mut b.prediction.graph.components{x.component_id=rename(&x.component_id);}
        for x in &mut b.prediction.graph.events{x.event_id=rename(&x.event_id);}
        for x in &mut b.prediction.graph.relations{
            x.subject_id=rename(&x.subject_id);x.object_id=rename(&x.object_id);
            for c in &mut x.supporting_component_ids{*c=rename(c);}
        }
        for x in &mut b.prediction.graph.identifiability{x.target_id=rename(&x.target_id);}
        let r=evaluate(&b).unwrap();assert_eq!(r.event_composition_edges.f1,Some(1.0));
        assert_eq!(r.source_association.f1,Some(1.0));
    }
    #[test] fn equal_support_ties_are_reported_as_ambiguous_not_matched() {
        let weights = vec![vec![1.0, 1.0], vec![1.0, 1.0]];
        let (matched, ambiguous) = stable_assignment(&weights);
        assert_eq!(matched, vec![None, None]);
        assert_eq!(ambiguous, 2);
    }
    #[test] fn sample_count_above_json_safe_integer_rejects() {
        let mut b = fixture();
        b.case.sample_count = MAX_SAFE_JSON_INTEGER + 1;
        assert_eq!(evaluate(&b), Err(ErrorKind::Clock));
    }
    #[test] fn nan_confidence_rejects(){
        let mut b=fixture();b.prediction.graph.events[0].confidence=Some(f64::NAN);
        assert_eq!(evaluate(&b),Err(ErrorKind::Confidence));
    }
    #[test] fn unknown_json_fields_reject(){
        let mut v:Value=serde_json::from_str(include_str!("../../../benchmarks/mel/fixtures/mel-hear-017-overlapping-chord-v0-1.json")).unwrap();
        v["prediction"]["unexpected"]=Value::Bool(true);
        assert!(serde_json::from_value::<Bundle>(v).is_err());
    }
}
