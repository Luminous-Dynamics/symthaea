# SMGF-CEF synthetic reference oracle v0.1

**Status:** research-only deterministic reference harness; not production sensor fusion.

This harness operationalizes the first narrow part of PR #14560: pairwise event association under acquisition lineage, clock transforms/uncertainty, and calibrated spatial support. It is standard-library-only and lives outside the Cargo workspace so it cannot silently become a runtime dependency.

## Contract

The oracle returns one of four states:
- `supports_common_cause`: independent acquisition roots, mapped event intervals with guaranteed overlap, and overlapping calibrated spatial support;
- `distinct_event`: valid temporal or spatial support is disjoint;
- `dependent_evidence`: any acquisition root is shared, so the pair cannot count as independent corroboration;
- `abstain`: clocks, calibration, coordinate frames, or uncertainty do not justify association.

A positive state means **consistency with a common-cause hypothesis**, not proof of physical causation. Fixture truth is scenario-authored and is not passed to the inference function.

Clock transforms use integer nanoseconds and parts-per-billion drift correction. Offset uncertainty and drift uncertainty are propagated to interval endpoints. Transforms are invalid outside their declared local-time validity interval. Different clock domains without a valid transform abstain.

## Run

```bash
python3 research/smgf-oracle/reference_oracle.py --fixtures research/smgf-oracle/fixtures_v0_1.json --out /tmp/smgf-cef-report.json
python3 -m unittest discover -s research/smgf-oracle -p 'test_*.py' -v
```

## Experimental arms

- `B1_time_only`: naive temporal-overlap fusion; ignores space and lineage.
- `A2_no_lineage`: applies temporal and spatial checks but ignores acquisition-root dependence.
- `B5_full_gate`: applies the full v0.1 contract.

This is not the full B0–B7 benchmark from #14560. It is a deterministic contract slice designed to expose false fusion, duplicate-evidence inflation, and unjustified certainty before adding learned encoders or HDC/CfC.

## Local reference receipt

- Suite: `SMGF-CEF-SYNTH-001`
- Cases: 12 synthetic cases
- Fixture SHA-256: `e9f2f84e1910e4040c2d94f44a0081294c86919f65e45082465b4e48dc5c4959`
- Unit tests: 9 passed locally
- B1 time-only exact-label accuracy: 50%; false fusions: 6
- A2 without lineage exact-label accuracy: 83.33%; false fusions: 2
- B5 full gate exact-label accuracy: 100%; false fusions: 0

These figures are fixture-contract smoke results only. They are not real-world performance, probability calibration, or SOTA comparisons.

## Limits and next qualification steps

1. Spatial support is 2-D isotropic radius support, not a general covariance/coordinate-transform model.
2. The fixtures are synthetic and small; scores are correctness smoke signals, not external performance results.
3. There are no learned models, probability calibration scores, hardware-energy measurements, or public-dataset claims in this version.
4. Port the contract into a Rust research crate only after the fixture schema and reference behavior are reviewed; require exact agreement on frozen fixtures.
5. Expand to multi-observation event graphs, calibrated common-cause likelihoods, correlated-but-distinct sources, echoes, source motion, and adversarial time transforms.
