//! Exact reference controls for evidence-independence claims.
//!
//! This is a benchmark fixture, not a production provenance ledger and not a
//! proof that physical sources are independent. A disjoint, complete lineage
//! is classified only as independent UNDER THE DECLARED ERROR/DEPENDENCE MODEL.
//!
//! Run from repository root:
//!   rustc --edition=2021 --test scripts/research/sdcb_evidence_independence_controls.rs -o /tmp/sdcb-evidence-independence
//!   /tmp/sdcb-evidence-independence

use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug, PartialEq, Eq)]
struct EvidenceRecord {
    id: String,
    physical_id: Option<String>,
    parents: Vec<String>,
    source_block: Option<String>,
    dependence_domains: Vec<String>,
    lineage_complete: bool,
    scope_qualified: bool,
}

impl EvidenceRecord {
    fn new(id: &str) -> Self {
        Self {
            id: id.to_owned(),
            physical_id: None,
            parents: Vec::new(),
            source_block: None,
            dependence_domains: Vec::new(),
            lineage_complete: true,
            scope_qualified: true,
        }
    }

    fn physical(mut self, value: &str) -> Self {
        self.physical_id = Some(value.to_owned());
        self
    }

    fn parent(mut self, value: &str) -> Self {
        self.parents.push(value.to_owned());
        self
    }

    fn source(mut self, value: &str) -> Self {
        self.source_block = Some(value.to_owned());
        self
    }

    fn domain(mut self, value: &str) -> Self {
        self.dependence_domains.push(value.to_owned());
        self
    }

    fn incomplete(mut self) -> Self {
        self.lineage_complete = false;
        self
    }

    fn unqualified(mut self) -> Self {
        self.scope_qualified = false;
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Independence {
    Dependent,
    IndependentUnderDeclaredModel,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Error {
    DuplicateId,
    UnknownEvidence,
    InvalidEmptyId,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct EvidenceGraph {
    records: HashMap<String, EvidenceRecord>,
}

impl EvidenceGraph {
    fn new(records: Vec<EvidenceRecord>) -> Result<Self, Error> {
        let mut graph = Self::default();
        for record in records {
            if record.id.trim().is_empty() {
                return Err(Error::InvalidEmptyId);
            }
            if graph.records.insert(record.id.clone(), record).is_some() {
                return Err(Error::DuplicateId);
            }
        }
        Ok(graph)
    }

    fn ancestry(&self, id: &str) -> Result<Option<HashSet<String>>, Error> {
        let mut found = HashSet::new();
        let mut active = HashSet::new();
        let complete = self.visit(id, &mut found, &mut active)?;
        if complete { Ok(Some(found)) } else { Ok(None) }
    }

    fn visit(
        &self,
        id: &str,
        found: &mut HashSet<String>,
        active: &mut HashSet<String>,
    ) -> Result<bool, Error> {
        if active.contains(id) {
            return Ok(false);
        }
        if found.contains(id) {
            return Ok(true);
        }
        let record = self.records.get(id).ok_or(Error::UnknownEvidence)?;
        if !record.lineage_complete || !record.scope_qualified {
            return Ok(false);
        }
        active.insert(id.to_owned());
        found.insert(id.to_owned());
        for parent in &record.parents {
            if !self.records.contains_key(parent) {
                active.remove(id);
                return Ok(false);
            }
            if !self.visit(parent, found, active)? {
                active.remove(id);
                return Ok(false);
            }
        }
        active.remove(id);
        Ok(true)
    }

    fn relation(&self, left: &str, right: &str) -> Result<Independence, Error> {
        let a = self.records.get(left).ok_or(Error::UnknownEvidence)?;
        let b = self.records.get(right).ok_or(Error::UnknownEvidence)?;

        if a.physical_id.is_some() && a.physical_id == b.physical_id {
            return Ok(Independence::Dependent);
        }
        if a.source_block.is_some() && a.source_block == b.source_block {
            return Ok(Independence::Dependent);
        }
        if intersects(&a.dependence_domains, &b.dependence_domains) {
            return Ok(Independence::Dependent);
        }

        let ancestors_a = self.ancestry(left)?;
        let ancestors_b = self.ancestry(right)?;
        let (Some(ancestors_a), Some(ancestors_b)) = (ancestors_a, ancestors_b) else {
            return Ok(Independence::Unknown);
        };

        if !ancestors_a.is_disjoint(&ancestors_b) {
            return Ok(Independence::Dependent);
        }

        // Shared metadata can live above the two leaf records. Compare the
        // complete ancestry closures, not only the direct evidence nodes.
        let markers_a = self.ancestry_markers(&ancestors_a)?;
        let markers_b = self.ancestry_markers(&ancestors_b)?;
        if !markers_a.physical_ids.is_disjoint(&markers_b.physical_ids)
            || !markers_a.source_blocks.is_disjoint(&markers_b.source_blocks)
            || !markers_a.dependence_domains.is_disjoint(&markers_b.dependence_domains)
        {
            return Ok(Independence::Dependent);
        }

        Ok(Independence::IndependentUnderDeclaredModel)
    }

    fn ancestry_markers(&self, ancestry: &HashSet<String>) -> Result<AncestryMarkers, Error> {
        let mut markers = AncestryMarkers::default();
        for id in ancestry {
            let record = self.records.get(id).ok_or(Error::UnknownEvidence)?;
            if let Some(physical_id) = &record.physical_id {
                markers.physical_ids.insert(physical_id.clone());
            }
            if let Some(source_block) = &record.source_block {
                markers.source_blocks.insert(source_block.clone());
            }
            for domain in &record.dependence_domains {
                markers.dependence_domains.insert(domain.clone());
            }
        }
        Ok(markers)
    }

    fn counts(&self) -> Counts {
        let mut physical = HashSet::new();
        let mut blocks = HashSet::new();
        let mut unlabelled_physical = 0usize;
        let mut unlabelled_blocks = 0usize;

        for record in self.records.values() {
            if let Some(id) = &record.physical_id {
                physical.insert(id.clone());
            } else if !record.parents.is_empty() {
                unlabelled_physical += 1;
            }
            if let Some(id) = &record.source_block {
                blocks.insert(id.clone());
            } else if !record.parents.is_empty() {
                unlabelled_blocks += 1;
            }
        }

        Counts {
            evidence_rows: self.records.len(),
            unique_physical_ids: physical.len(),
            records_without_physical_id: unlabelled_physical,
            unique_source_blocks: blocks.len(),
            records_without_source_block: unlabelled_blocks,
        }
    }
}

#[derive(Clone, Debug, Default)]
struct AncestryMarkers {
    physical_ids: HashSet<String>,
    source_blocks: HashSet<String>,
    dependence_domains: HashSet<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Counts {
    evidence_rows: usize,
    unique_physical_ids: usize,
    records_without_physical_id: usize,
    unique_source_blocks: usize,
    records_without_source_block: usize,
}

fn intersects(left: &[String], right: &[String]) -> bool {
    left.iter().any(|x| right.iter().any(|y| x == y))
}

fn fmt_relation(value: Independence) -> &'static str {
    match value {
        Independence::Dependent => "DEPENDENT",
        Independence::IndependentUnderDeclaredModel => "INDEPENDENT_UNDER_DECLARED_MODEL",
        Independence::Unknown => "UNKNOWN",
    }
}

fn fixture_graph() -> EvidenceGraph {
    EvidenceGraph::new(vec![
        EvidenceRecord::new("cal-standard-shared"),
        EvidenceRecord::new("cal-standard-a"),
        EvidenceRecord::new("cal-standard-b"),
        EvidenceRecord::new("raw-block-17"),
        EvidenceRecord::new("raw-block-18"),
        EvidenceRecord::new("front-end-a"),
        EvidenceRecord::new("front-end-b"),
        EvidenceRecord::new("environmental-ingress-episode-7"),
        EvidenceRecord::new("sensor-a")
            .physical("instrument-serial-A")
            .parent("cal-standard-shared")
            .parent("front-end-a")
            .source("source-block-17"),
        EvidenceRecord::new("sensor-a-alias")
            .physical("instrument-serial-A")
            .parent("cal-standard-shared")
            .parent("front-end-a")
            .source("source-block-17"),
        EvidenceRecord::new("reference-a")
            .physical("reference-serial-A")
            .parent("cal-standard-shared")
            .source("reference-block-A"),
        EvidenceRecord::new("reference-b")
            .physical("reference-serial-B")
            .parent("cal-standard-shared")
            .source("reference-block-B"),
        EvidenceRecord::new("derived-stream-a")
            .physical("pipeline-A")
            .parent("raw-block-17")
            .source("derived-source-17"),
        EvidenceRecord::new("derived-stream-b")
            .physical("pipeline-B")
            .parent("raw-block-17")
            .source("derived-source-17-copy"),
        EvidenceRecord::new("independent-reference-a")
            .physical("reference-serial-C")
            .parent("cal-standard-a")
            .parent("front-end-a")
            .source("independent-block-C"),
        EvidenceRecord::new("independent-reference-b")
            .physical("reference-serial-D")
            .parent("cal-standard-b")
            .parent("front-end-b")
            .source("independent-block-D"),
        EvidenceRecord::new("environment-reference-a")
            .physical("reference-serial-E")
            .parent("cal-standard-a")
            .domain("environmental-ingress-episode-7")
            .source("environment-block-E"),
        EvidenceRecord::new("environment-reference-b")
            .physical("reference-serial-F")
            .parent("cal-standard-b")
            .domain("environmental-ingress-episode-7")
            .source("environment-block-F"),
        EvidenceRecord::new("unknown-reference")
            .physical("reference-serial-G")
            .parent("missing-calibration-event")
            .source("unknown-block")
            .incomplete(),
        EvidenceRecord::new("unqualified-reference")
            .physical("reference-serial-H")
            .parent("cal-standard-b")
            .source("unqualified-block")
            .unqualified(),
    ])
    .expect("frozen fixture graph has unique record IDs")
}

fn main() {
    let graph = fixture_graph();
    let pairs = [
        ("sensor-a", "sensor-a-alias"),
        ("reference-a", "reference-b"),
        ("derived-stream-a", "derived-stream-b"),
        ("independent-reference-a", "independent-reference-b"),
        ("environment-reference-a", "environment-reference-b"),
        ("unknown-reference", "independent-reference-a"),
        ("unqualified-reference", "independent-reference-a"),
    ];
    for (left, right) in pairs {
        match graph.relation(left, right) {
            Ok(result) => println!("{left},{right},{}", fmt_relation(result)),
            Err(error) => println!("{left},{right},ERROR:{error:?}"),
        }
    }
    let c = graph.counts();
    println!(
        "counts,evidence_rows={},unique_physical_ids={},unique_source_blocks={}",
        c.evidence_rows, c.unique_physical_ids, c.unique_source_blocks
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_alias_for_same_physical_instrument_adds_no_independence() {
        let graph = fixture_graph();
        assert_eq!(
            graph.relation("sensor-a", "sensor-a-alias").unwrap(),
            Independence::Dependent
        );
        let counts = graph.counts();
        assert_eq!(counts.unique_physical_ids, 11);
        assert_eq!(counts.unique_source_blocks, 11);
        assert_eq!(counts.evidence_rows, 20);
    }

    #[test]
    fn shared_calibration_standard_prevents_independence_claim() {
        let graph = fixture_graph();
        assert_eq!(
            graph.relation("reference-a", "reference-b").unwrap(),
            Independence::Dependent
        );
    }

    #[test]
    fn two_derived_streams_from_one_raw_block_are_dependent() {
        let graph = fixture_graph();
        assert_eq!(
            graph.relation("derived-stream-a", "derived-stream-b").unwrap(),
            Independence::Dependent
        );
    }

    #[test]
    fn disjoint_complete_qualified_chains_are_independent_only_under_declared_model() {
        let graph = fixture_graph();
        assert_eq!(
            graph.relation("independent-reference-a", "independent-reference-b").unwrap(),
            Independence::IndependentUnderDeclaredModel
        );
    }

    #[test]
    fn shared_environmental_failure_domain_prevents_independence_claim() {
        let graph = fixture_graph();
        assert_eq!(
            graph.relation("environment-reference-a", "environment-reference-b").unwrap(),
            Independence::Dependent
        );
    }

    #[test]
    fn missing_or_incomplete_ancestry_returns_unknown() {
        let graph = fixture_graph();
        assert_eq!(
            graph.relation("unknown-reference", "independent-reference-a").unwrap(),
            Independence::Unknown
        );
    }

    #[test]
    fn unqualified_independence_scope_returns_unknown() {
        let graph = fixture_graph();
        assert_eq!(
            graph.relation("unqualified-reference", "independent-reference-a").unwrap(),
            Independence::Unknown
        );
    }

    #[test]
    fn duplicate_record_ids_are_rejected() {
        let records = vec![EvidenceRecord::new("same"), EvidenceRecord::new("same")];
        assert_eq!(EvidenceGraph::new(records), Err(Error::DuplicateId));
    }

    #[test]
    fn absent_record_is_an_error_not_independence() {
        let graph = fixture_graph();
        assert_eq!(
            graph.relation("sensor-a", "not-present"),
            Err(Error::UnknownEvidence)
        );
    }
    #[test]
    fn shared_source_block_is_dependent_even_with_distinct_parents_and_pipelines() {
        let graph = EvidenceGraph::new(vec![
            EvidenceRecord::new("lineage-a"),
            EvidenceRecord::new("lineage-b"),
            EvidenceRecord::new("copy-a")
                .physical("pipeline-copy-a")
                .parent("lineage-a")
                .source("same-raw-block"),
            EvidenceRecord::new("copy-b")
                .physical("pipeline-copy-b")
                .parent("lineage-b")
                .source("same-raw-block"),
        ]).unwrap();
        assert_eq!(
            graph.relation("copy-a", "copy-b").unwrap(),
            Independence::Dependent
        );
    }

    #[test]
    fn cyclic_lineage_fails_closed_to_unknown() {
        let graph = EvidenceGraph::new(vec![
            EvidenceRecord::new("cycle-a").parent("cycle-b"),
            EvidenceRecord::new("cycle-b").parent("cycle-a"),
        ]).unwrap();
        assert_eq!(
            graph.relation("cycle-a", "cycle-b").unwrap(),
            Independence::Unknown
        );
    }

    #[test]
    fn shared_parent_failure_domain_is_inherited_by_leaf_evidence() {
        let graph = EvidenceGraph::new(vec![
            EvidenceRecord::new("cause-path-a").domain("shared-weather-front"),
            EvidenceRecord::new("cause-path-b").domain("shared-weather-front"),
            EvidenceRecord::new("reference-child-a")
                .physical("ref-child-a")
                .parent("cause-path-a")
                .source("block-child-a"),
            EvidenceRecord::new("reference-child-b")
                .physical("ref-child-b")
                .parent("cause-path-b")
                .source("block-child-b"),
        ]).unwrap();
        assert_eq!(
            graph.relation("reference-child-a", "reference-child-b").unwrap(),
            Independence::Dependent
        );
    }

    #[test]
    fn shared_parent_physical_alias_is_inherited_by_leaf_evidence() {
        let graph = EvidenceGraph::new(vec![
            EvidenceRecord::new("physical-parent-a").physical("same-upstream-instrument"),
            EvidenceRecord::new("physical-parent-b").physical("same-upstream-instrument"),
            EvidenceRecord::new("reference-child-a")
                .physical("ref-child-a")
                .parent("physical-parent-a")
                .source("block-child-a"),
            EvidenceRecord::new("reference-child-b")
                .physical("ref-child-b")
                .parent("physical-parent-b")
                .source("block-child-b"),
        ]).unwrap();
        assert_eq!(
            graph.relation("reference-child-a", "reference-child-b").unwrap(),
            Independence::Dependent
        );
    }

    #[test]
    fn shared_parent_source_block_is_inherited_by_leaf_evidence() {
        let graph = EvidenceGraph::new(vec![
            EvidenceRecord::new("source-parent-a").source("same-upstream-raw-block"),
            EvidenceRecord::new("source-parent-b").source("same-upstream-raw-block"),
            EvidenceRecord::new("reference-child-a")
                .physical("ref-child-a")
                .parent("source-parent-a")
                .source("block-child-a"),
            EvidenceRecord::new("reference-child-b")
                .physical("ref-child-b")
                .parent("source-parent-b")
                .source("block-child-b"),
        ]).unwrap();
        assert_eq!(
            graph.relation("reference-child-a", "reference-child-b").unwrap(),
            Independence::Dependent
        );
    }

}
