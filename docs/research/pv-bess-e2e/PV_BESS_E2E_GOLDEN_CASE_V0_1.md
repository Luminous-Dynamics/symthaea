# PV-BESS-E2E-001 — Four-system golden case v0.1

**Status:** public synthetic integration contract; static conformance only.  
**Parent:** Symthaea issue #10463.  
**Branch:** `research/pv-bess-e2e-golden-case-v0.1`, created from timestamp-hardened underwriting oracle head `f3e57a693f072a145cfe5385a7e5c86e88d0212d`.

## Purpose

Compose existing public work without creating a second optimizer, physics engine, financial engine, or evidence ledger. This is a deterministic synthetic case and an integration contract, not a real South African project, underwriting opinion, bankability assessment, investment recommendation, regulatory interpretation, or operating instruction.

## Ownership and pinned upstream work

| Owner | Responsibility | Pinned public work | Observed exact-head status |
|---|---|---|---|
| Symthaea | Decision-time evidence gates, synthetic case oracle, dated finance primitives | #10444 head `89386e303837898e013e14a9c778c135c9202d26`; strict UTC fix #14548 head `f3e57a693f072a145cfe5385a7e5c86e88d0212d`; XNPV/XIRR #10440 head `621e87fd9b8dd97e128b759463d53e54d7da49a6` | Dedicated underwriting oracle and dated cash-flow workflows succeeded; broad CI path-filter skipped |
| Mycelix | Canonical project evidence references, issuer and DeSci provenance | #5797 head `5c0de23e461e95ef1ab669153bdecaba33f07ca7` | Schema/docs/fixtures exist; observed CI skipped; live provider not deployed |
| Sol-Atlas | PVGIS v6 response time semantics and separate site/POC evidence | #1017 head `2daf3152959d7a5c6e2449968e57f1a9912c1e0f` | PVGIS temporal conformance and repository Check succeeded; fixture is official OpenAPI documentation, not site capture |
| Symtropy | Physical envelope, M&V and forecast calibration receipts | #3574/#8198 M&V accessor-fix head `05b18a1caa8093b50d2a01001ffe38bf09770bdd`; #3595 forecast head `40d6d87cfd4019dc2ac01ec8589100476aed680b` | No workflow runs found on inspected heads; draft components only |

These are branch snapshots, not merged mainline dependencies. Exact blob pins and paths are recorded in `owner-pins-v0.1.json`.

## Deterministic synthetic energy case

24 hourly intervals; all values are synthetic:

| Flow | MWh |
|---|---:|
| PV AC generation | 100.0 |
| Direct PV to point of connection | 80.0 |
| PV charge to BESS | 10.0 |
| BESS discharge to POC | 8.8 |
| Curtailment | 10.0 |
| Plant auxiliaries | 0.8 |
| Storage conversion losses | 1.2 |
| Grid import | 0.0 |
| Grid export | 88.0 |
| Initial / final SOC | 100.0 / 100.0 |

The frozen identities are:
- PV allocation: `100 = 80 + 10 + 10`.
- BESS: `10 = 8.8 + 1.2`, conditional on no net SOC change.
- POC export: `88 = 80 + 8.8 - 0.8`.
- Whole-plant AC balance: `100 + 0 = 88 + 10 + 0.8 + 1.2`.

This is an arithmetic oracle, not a PVGIS time series, SAM/REopt run, dispatch policy or physical battery result.

## Hard semantic boundaries

1. A regional resource/grid-capacity map is not a project-specific connection allocation.
2. Site, project, asset, POC and measurement boundary identities must match exactly.
3. Valid time and known-at/receipt time are distinct; future-known evidence is excluded from historical replay.
4. A valid signature is not issuer authority; issuer authority is not factual truth.
5. A model output is not a meter reading. Model qualification is version-, site-, capacity- and domain-bounded.
6. Mycelix provider unavailability yields `indeterminate`; it never yields `verified`.
7. The PVGIS example is documentation-only. Preserve the source-hour axis and `time_offset`; do not apply shifts or join to load/tariff/outage traces until a reviewed transformation policy exists.
8. M&V model fit is not causal attribution. Positive savings require a separately evidenced conservative lower bound above zero.
9. Simultaneous forecast intervals are not a joint scenario distribution. Conformal coverage depends on exchangeability; unknown dependence stays indeterminate.
10. Equal-weight stress cases are not event probabilities. A perfect-information lower bound is not an operational policy.
11. SAWEM participant admission, bidding, dispatch and settlement are out of scope.
12. Public fixture expected values are not a blind benchmark or a real project assessment.

## Hostile panel

The 16 mutations in `hostile-panel-v0.1.json` freeze expected fail-closed/indeterminate dispositions: regional capacity substitution, stale profile, underallocated MW, wrong POC, CRS substitution, expired rights, future-known evidence, unauthorized issuer, copied source family, energy-conservation failure, missing auxiliary/curtailment, model-to-meter promotion, invalid P90 ordering, unknown dependence promoted to CVaR, stale/out-of-domain physical model, and provider-unavailable promoted to verified.

The local Python audit checks the manifest and synthetic equations; it does not yet execute all 16 mutations through upstream Rust services. The panel defines the integration contract for that next adapter-level test.

## Validation and claim ceiling

Local static audit outcome: `PASS_SYNTHETIC_MANIFEST_CONFORMANCE_ONLY_NOT_UNDERWRITING`. This validates exact pins, owner boundaries, fixture semantics, the 4 energy identities and hostile-case registration. It does not execute the upstream services, validate live evidence bytes, run a physical yield model, or qualify a real POC.

## Next integration sequence

1. Consume each owner receipt by exact schema/version and commit/blob digest.
2. Add fixture adapters, not duplicated engines.
3. Exercise each hostile mutation against the responsible owner's validator and compare expected dispositions.
4. Add one acquired, rights-cleared PVGIS capture while preserving original bytes and the untouched source-hour/time-offset semantics.
5. Add a real site/POC evidence profile only when issuer/effective-date records exist.
6. Run matched SAM and REopt cases with identical time series, tariffs, technical limits, degradation and financial assumptions.
7. Add a separately calibrated rolling-horizon policy comparison; do not use perfect foresight as the deployment baseline.

No live capital allocation, dispatch, bidding, trading, settlement, project action, bankability or regulatory conclusion is produced.

## Sequential 24-hour trace

The aggregate known-answer arithmetic is now accompanied by `synthetic-24h-intervals-v0.1.csv`, a deterministic 24-row hourly UTC trace. It carries per-interval PV allocation, BESS charge/discharge and conversion losses, plant auxiliaries, POC import/export, and start/end SoC.

The local reference auditor verifies the exact CSV SHA-256, strict hourly UTC contiguity, per-interval PV allocation, sequential SoC transition, net POC export, whole-plant AC conservation, SoC bounds, and no simultaneous charge/discharge in this fixture. The pinned trace SHA-256 is:

`869612515949c19370d7b0b12e400ad1919629196e760c23ab0b931ed4285aca`

Expected local status: `PASS_INTERVAL_ENERGY_AND_SOC_AUDIT`, 24 intervals, maximum absolute identity residual approximately (1.1\times10^{-9}) MWh (tolerance (10^{-8}) MWh). The trace is synthetic; this is interval arithmetic and SoC continuity validation only, not a physical model, meter, site forecast, grid-feasibility or underwriting result.
