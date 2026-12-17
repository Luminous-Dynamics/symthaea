# REL-ECO-002 synthetic temporal-network fixtures

All fixtures are generated examples only: not field observations, a biological dataset, or evidence of ecological efficacy.

- baseline-t0: two observed positive pollination links and two explicitly surveyed non-detections.
- stable-t1: same assessed network in a later window.
- strength-rewire-t1: same topology, changed strength values.
- edge-gain-t1: one previously non-detected dyad is detected later.
- edge-loss-t1: one previously detected dyad is not detected later.
- lower-effort-t1: lower effort; comparison refuses by default.
- evidence-mismatch-t1: inferred evidence cannot be compared with observed evidence.
- potential-network-t1: potential/inferred network cannot be pooled with realized/observed.
- taxonomic-genus-t1: coarser resolution; refuse without reviewed harmonization.
- isolated-taxon-t1: a new detection with no links; preserve it as an isolated node.
- zero-detection-t0/t1: no positive links; empty-union Jaccard is null/Unknown.
- missing-strength-t1: topology remains comparable; strength is Unknown.
- unassessed-dyad-t1: one pair omitted; it is unassessed, not negative, and changed coverage blocks comparison.
- duplicate-edge-invalid: duplicate edge key; reject.
- self-edge-invalid: self-edge; reject under v1.0.

An edge-assessments row is explicit. observed_not_detected is limited to its survey, protocol, site and time window. A pair absent from the array has no assessment. The pair manifest is comparison-cases-v1.json.

The JSON Schema defines the wire structure. The pure-std Rust `temporal_network` module performs semantic validation for endpoint references, evidence/status consistency, duplicate keys, self-edges, sample/detection counts, coverage fractions and provenance binding; it then checks cross-snapshot comparability. Its unit tests are authored but have not yet been compiled or run.
