# SMGF-CEF synthetic reference oracle v0.1

**Status:** research-only deterministic reference harness; not production sensor fusion.

This harness operationalizes a narrow part of PR #14560: pairwise event association under clock uncertainty and calibrated spatial support, plus a separate assessment of acquisition-lineage dependence. It is standard-library-only and lives outside the Cargo workspace.

## Contract

Two questions are evaluated independently:
- Event association: whether supplied temporal and spatial supports are consistent with a common-source event hypothesis, are disjoint, or require abstention.
- Evidence independence: whether acquisition-root sets are independent, dependent, or unknown.

A shared acquisition root does not mean two observations describe different events. It means they cannot be counted as independent corroboration. The fusion policy therefore distinguishes independent corroboration from same-event views that must not add independent confidence.

A positive association state is consistency with a common-cause hypothesis, not proof of physical causation. Ground truth is scenario-authored and is not supplied to the inference function.

Clock transforms use integer nanoseconds and parts-per-billion drift correction. Offset uncertainty and drift uncertainty are propagated to each interval endpoint. Transforms are invalid outside their declared local-time validity interval. Different clock domains without a valid transform abstain.

## Run

~~~bash
python3 research/smgf-oracle/reference_oracle.py --fixtures research/smgf-oracle/fixtures_v0_1.json --out /tmp/smgf-cef-report.json
python3 -m unittest discover -s research/smgf-oracle -p 'test_*.py' -v
~~~

## Experimental arms

- B1_time_only: possible temporal overlap only; ignores space and lineage and assumes independence.
- A2_no_lineage: applies temporal and spatial checks but ignores acquisition-root dependence.
- B5_full_gate: evaluates event association and source dependence separately.

This is a contract slice, not the full B0–B7 benchmark from #14560.

## Local reference receipt

- Suite: SMGF-CEF-SYNTH-001
- Cases: 12 synthetic cases
- Fixture SHA-256: d972affb8755f4d0b1602d6935120d2f85ac4446196266c2a354cfb09ec22e75
- Unit tests: 10 passed locally
- B1 time-only: 66.67% association accuracy; 4 false associations; 2 false-independence decisions
- A2 without lineage: 100% association accuracy; 83.33% dependence accuracy; 2 false-independence decisions
- B5 full gate: 100% association accuracy; 100% dependence accuracy; 100% joint accuracy; zero false associations and zero false-independence decisions

These are small, scenario-authored contract smoke results only. They are not real-world performance, probability calibration, or SOTA comparisons. The full gate's 100% reflects that it implements the exact constraints encoded in these 12 fixtures; it does not establish generalization.

## Limits and next qualification steps

1. Spatial support is 2-D isotropic radius support, not a general covariance/coordinate-transform model.
2. The fixtures are synthetic and small; scores are correctness smoke signals, not external performance results.
3. There are no learned models, probability calibration scores, hardware-energy measurements, or public-dataset claims in this version.
4. Port the contract into a Rust research crate only after the fixture schema and reference behavior are reviewed; require exact agreement on frozen fixtures.
5. Expand to multi-observation event graphs, calibrated common-cause likelihoods, correlated-but-distinct sources, echoes, source motion, and adversarial time transforms.
