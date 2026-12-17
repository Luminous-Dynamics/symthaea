# PDOM v0.5 — Competitive reality check and interoperability thesis

**Date:** 17 December 2026  
**Status:** desk research; no vendor hands-on evaluation or independent comparative test performed.

## Corrected industry baseline

PDOM must not position itself as the missing plasma dashboard or assume that suppliers stop at generator telemetry.

| Capability | Publicly documented current examples | Consequence for PDOM |
|---|---|---|
| Generator/jet process control | Plasmatreat PCU monitors plasma generation, electrical power, process gas flow, pressure, optical signal and rotation; manages recipes and user roles. | Do not rebuild a PLC/controller or generic parameter dashboard. |
| Production trace and quality support | Plasmatreat describes recorded process values, deviation detection, maintenance indication, interfaces to automation, and quality/audit documentation. | Integrate vendor-native traces and preserve their schema/version; do not claim traceability is absent. |
| Contract validation/service | Plasmatreat contract services describe application-dependent documentation such as degree of activation, treatment width and layer thickness, and traceability for treated parts. | Vendor-supported process validation is an incumbent that must be measured in any customer comparison. |
| Integrated system monitoring | Surfx AFC-600 documents real-time RF-power, gas-flow and source-temperature control; power tuning; recipes; alarms; Ethernet logging and remote control. | A second example of established control capability; integration must be demonstrated rather than presumed. |
| Wettability / adhesion tests | ISO 19403-2:2024 covers contact-angle-based surface-free-energy measurement. ISO 2409:2020 is a cross-cut separation test and explicitly not an adhesion measurement. ISO 4624:2023 covers pull-off adhesion for coating systems. ISO 4587:2003 specifies tensile lap-shear for rigid-to-rigid bonded assemblies and was confirmed current in 2026. | Choose test method by application and state what it does not establish; never use contact angle or cross-cut class as a universal bond endpoint. |
| Adhesive comparison | ASTM D1002-26 covers apparent shear strength of standard metal-to-metal single-lap joints; the standard warns against extrapolating test strength directly to differently designed joints. | The endpoint is a controlled comparator, not a product design allowable. Materials and joint construction matter. |

## Sources and evidence

- Plasmatreat PCU process control: https://www.plasmatreat.com/en/products-and-services/process-control
- Plasmatreat semiconductor process integration and interfaces: https://www.plasmatreat.ch/en/news-and-stories/news-and-press/detail/plasma-for-stable-surface-processes-in-chip-manufacturing
- Plasmatreat contract service: https://www.plasmatreat.com/en/products-and-services/service-support/contract-service
- Surfx AFC-600 datasheet: https://www.surfxtechnologies.com/wp-content/uploads/2023/08/AFC-600-Datasheet-1.4.pdf
- ISO 19403-2:2024: https://www.iso.org/standard/87262.html
- ISO 2409:2020: https://www.iso.org/standard/76041.html
- ISO 4624:2023: https://www.iso.org/standard/83350.html
- ISO 4587:2003 (confirmed current in 2026): https://www.iso.org/standard/34852.html
- ASTM D1002-26: https://store.astm.org/d1002-26.html
- NIST traceability policy: https://www.nist.gov/metrology/metrological-traceability

## Revised differentiation hypothesis

The plausible opportunity is a **vendor-neutral evidence and qualification fabric** that composes with vendor controls, MES/QMS, LIMS and laboratory methods. This is a hypothesis, not a demonstrated competitive moat.

A PDOM adapter should:

1. Preserve the source-native vendor trace and exact equipment/software/schema version.
2. Produce a normalized projection without deleting unknown or vendor-specific fields.
3. Bind all unit conversions, clock synchronization, calibration references and uncertainty to explicit mappings.
4. Separate measured equipment telemetry from inferred delivered dose and measured target outcome.
5. Bind measurements to the tested material/lot, geometry, treatment event and downstream specimen genealogy.
6. Permit a second vendor/site/lab to replay the evidence package without the original vendor's private application stack.
7. Record a scoped invalidation assessment when the vendor head, recipe, controller version, calibration, test method, substrate, adhesive or site changes.
8. Calculate the evidence effort and time/cost to requalify against the buyer's current vendor-supported workflow.

A normalized database that silently erases native semantics is a failure. The canonical source record, mapping version and normalized value must all be preserved.

## Head-to-head benchmark design

Do not claim superiority until tested against a real vendor-supported workflow and the customer's current quality system.

### Comparator arms

- A: vendor-supported process control and documentation as delivered.
- B: customer MES/QMS/LIMS plus its existing validation procedure.
- C: PDOM evidence bundle with the same source traces, calibrated downstream methods and same target claim.

Keep the same process, materials/lots, endpoints, staff time accounting and evidence request. An independent reviewer should assess the evidence packages blinded to method where practical.

### Metrics

| Metric | Operational definition | Desired direction |
|---|---|---|
| Evidence completeness | Fraction of predeclared required fields/artifacts present and in scope | Higher |
| False-safe rate | Critical invalid/inapplicable evidence bundle accepted by the workflow | Zero on frozen negatives |
| Correct abstention | Incomplete/out-of-envelope bundle blocked rather than promoted | Higher |
| Replayability | Independent reviewer can reconstruct normalized record and claims from source artifacts | Higher |
| Mapping effort | Engineering hours and exceptions to ingest a new vendor/controller version | Lower |
| Requalification burden | Time, cost and repeated tests after a controlled change | Lower, with no loss of rigor |
| Transfer performance | Accuracy/calibration/abstention for held-out vendor, lab, site, material lot and method context | Better calibrated, not merely higher accuracy |
| End-to-end utility | Cost per accepted useful output including process, quality, evidence and requalification costs | Lower |

### Frozen adversarial tests

Include unit conversion ambiguity, unit mismatch, missing/expired calibration, instrument substitution, timestamp drift, recipe digest change, equipment firmware change, material/lot substitution, test-method revision change, missing raw trace, missing endpoint evidence, unsupported dose inference, lineage cycle and attempted parent-loss-to-detoxification promotion.

### Decision rule

PDOM only has a defensible advantage if it improves evidence portability and independent replay, or reduces qualification/change cost, without increasing the false-safe rate or weakening uncertainty, safety, materials-integrity or domain-specific gates. Vendor systems may remain superior for their own equipment's real-time control.

## Internal work that requires no outreach

1. Build synthetic adapters for two deliberately different telemetry conventions and verify normalization preserves raw bytes and unknown fields.
2. Extend the v0.5 receipt audit to validate unit mapping provenance, timebase offsets, recipe digest, firmware/controller revision and event-to-specimen linkage.
3. Build a frozen vendor-change adversarial corpus before touching real vendor data.
4. Create a reference method map for surface endpoints: contact angle, cross-cut classification, pull-off, lap-shear, peel and barrier tests; mark applicability and non-claims.
5. Curate public literature with extraction confidence and full source provenance; preserve study/lab/reactor/crop/lot grouping for leakage-safe validation.
6. Benchmark PDOM against the baseline workflow as soon as public synthetic/academic example traces are available. Never invent a vendor's private trace format.

## Hard boundary

A PDOM verifier can check bytes and metadata relationships. It cannot determine that a calibration certificate is authentic, that a method is accredited, that an instrument is fit for purpose, or that a plasma treatment worked. Those decisions require domain experts, measurement-system analysis and independent experiments. It must never outclaim the evidence it actually verifies.
