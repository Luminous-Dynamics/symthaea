# SA-ECO-OBS-001 — Federated South African biodiversity and environmental observations

**Version:** 0.1.0  
**Status:** source inventory and interoperability contract proposed; no source dataset downloaded or ingested  
**Tracking issue:** #14549  
**Owner:** symthaea-ecology  
**Related:** REL-ECO-001 (#14495), POLL-RING-001 (#14541), VECTOR-TRIAL-001 (#14544), SA-MAC-REPRO-001 (#14503), VARROA-RESILIENCE-001 (#14504)

## 1. Decision

Build a **federated evidence map**, not a new ecological data lake.

South Africa has large biodiversity-occurrence, environmental-observation and public-health information systems. Their records differ in taxonomic scope, sampling effort, access rights, spatial precision, temporal frequency, calibration, quality assurance and independent sampling unit.

The programme should preserve the source system as the authority. Store stable dataset identifiers, versioned metadata, retrieval manifests, hashes where files are acquired, permissions and transforms. Do not silently flatten heterogeneous records into one graph or scalar.

## 2. Verified source map (17 December 2026)

### 2.1 SANBI-GBIF

The South African GBIF node advertises more than 32 million biodiversity occurrence records from South African institutions. This is a portal-wide dynamic count across taxa and dataset publishers, not a dedicated pollinator collection and not a uniform licence.

Use for: species occurrence context, taxonomic distribution, coarse habitat/region stratification, and discovery of published source datasets.

Do not infer from a GBIF occurrence row: local abundance, absence, interaction, flowering status, pollination efficacy or population trend without effort-aware repeated observations. Preserve each publisher dataset DOI/key, occurrence basis, coordinate uncertainty, event date, taxonomic determination, licence and source citation. Some coordinates may be generalized or sensitive.

### 2.2 BODATSA — Botanical Database of Southern Africa

The SANBI GBIF IPT page reports a latest resource version published 29 September 2026, CC BY 4.0, with 1,357,958 downloadable occurrence records in its Darwin Core Archive (163 MB). GBIF's resource description reports 1,352,990 occurrences in a prior snapshot; these are distinct release snapshots and should not be merged as two datasets.

Use for: plant distribution / herbarium context, taxonomic name authority and floristic strata. It does **not** directly measure flower abundance, flowering phenology, pollen deposition or fruit/nut set. Herbarium collecting effort and spatial-temporal bias must be modelled.

### 2.3 SABAP2 — Southern African Bird Atlas Project 2

The GBIF occurrence record is licensed CC BY 4.0. Use for regional avian community context, potential trophic covariates and broad ecosystem-change context. It is not an insect-pollinator or vector dataset. Check atlas protocol, sampling unit, effort and reporting history before using changes in records as changes in abundance.

### 2.4 FBIS — Freshwater Biodiversity Information System

FBIS describes itself as an open-access platform hosting about 800,000 South African freshwater biodiversity records, harmonized across multiple source datasets.

Use for: freshwater community, aquatic insect, hydrological/ecological condition and watershed context. Preserve each record's originating dataset, collection method, sampling effort, waterbody, event time, taxonomic resolution and rights. Do not mix aquatic macroinvertebrate records with terrestrial pollinator event counts.

### 2.5 SAEON Observations Database and Observations Monitor

SAEON exposes a national environmental time-series API and a public Observations Monitor for weather and eddy-covariance stations. The current API overview reports 37 sites, 284 stations, 1,035 instruments, 1,798 sensors, 1,506 datasets and 68,700,111 verified observations. The separate Observations Monitor reports two figures—141,868,376 and 324,489,718—and a last sync of 4 December 2026. Its page labels these counters inconsistently between its headline and data-description sections (available entries vs full dataset / raw archive). Treat the exact mapping and semantics as unresolved until reconciled against the API; neither value is a verified unique biological sample count.

These are service counters / data layers, not additive sample totals and not necessarily unique observations. Some site/table/data API calls require sign-in. Dataset-level access, licences, calibration records, units, sensor metadata, missing intervals and quality flags must be checked before reuse.

Use for: covariates and long time series (weather, microclimate, hydrology, fluxes, disturbance context). Do not use environmental time series alone as biological observation, disease incidence or interaction evidence.

### 2.6 EFTEON — Expanded Freshwater and Terrestrial Environmental Observation Network

EFTEON describes six distributed ecosystem-human landscape platforms spanning major biomes and modified landscapes. Planned/open data products include remotely sensed imagery, meteorological/hydrological/flux time series, biodiversity indicators, disturbances and social-ecological surveys. The published portfolio is growing: distinguish a programme's intended product from a site/data table that is already publicly downloadable.

Use for: future site-level validation and integrated environmental context, once the exact site, dataset and version are published.

### 2.7 SANParks Biodiversity Information Management System (BIMS)

The public BIMS page reports 13,419,916 occurrence records across taxa, including 126,104 insect records. However, its access page says the system is available to registered SANParks staff assigned access to relevant data; sensitive records are restricted. The BIMS user agreement requires dataset-level/source citations.

Use only through authorized custodian access or published derivative datasets. Do not call the whole platform an open downloadable dataset, scrape restricted records, or expose sensitive localities.

### 2.8 South African DHIS2 malaria tracker

The National Vector Control Strategy 2023–2027 states that routine/reactive entomological and vector-intervention data are captured in the malaria DHIS2 tracker, alongside parasitology and intervention-coverage modules. No general public bulk download was located during this inventory.

Treat as authority-controlled public-health data. Any access requires Department/provincial custodian permission, ethics / governance as applicable, data minimization and de-identification. Do not assume a publicly described national system provides open raw records.

### 2.9 Linked research datasets

- **Limpopo macadamia Dryad 2023/2024:** readmes declare CC0 1.0; data bytes and checksums remain outstanding. Both describe ten-farm Limpopo research with overlapping 2019–2020 periods. The source crosswalk in #14503/#14519 must be completed before pooling or claiming independent replication.
- **AutoPollS 2026:** article DOI 10.5281/zenodo.19360800 is cited as Zenodo/AWS for data, code and images; exact record/files/licence/AWS path remain unresolved (#14546). Older code-only archives 17759036 and 18868097 must not be substituted.
- **Varroa genomic data:** public BioProject PRJNA1083455 is a large raw-read candidate, but not locally acquired; pooled-worker design, accession/phenotype links and compute costs must be audited before analysis (#14504/#14520).

## 3. Paradigm: federate evidence, do not flatten modality

Keep at least these evidence domains distinct:

1. Taxon occurrence / collection (e.g. GBIF, BODATSA, SABAP2).
2. Repeated survey / monitoring event (protocol, effort and detection required).
3. Instrumental environmental measurement (units, calibration, interval and gap status).
4. Direct interaction observation (roles, interaction type, observed/inferred status).
5. Functional endpoint (pollen, plant reproduction, crop outcome, ecosystem process).
6. Intervention / management process (assignment, coverage, fidelity, standard of care).
7. Human epidemiology / clinical outcome (controlled access and privacy).
8. Model estimate / forecast (model, calibration, assumptions and holdout).

A nearby climate station does not turn a species occurrence into a measured microclimate exposure. A plant specimen does not prove flowers were open. A visit record does not prove pollen transfer. Mosquito occurrence does not prove vector competence or human infection. Each promotion requires a separate evidence object.

## 4. Common source-reference envelope

The companion JSON contract defines the proposed minimum envelope. It deliberately stores:
- immutable dataset and source identifiers;
- version, licence, access tier and allowed purpose;
- source-native terms and native row keys;
- event / independent unit hierarchy;
- UTC interval / timezone / CRS / spatial uncertainty;
- taxonomic reference and determination status;
- observation method, effort, detection and missingness;
- direct / inferred / modelled evidence class and uncertainty;
- hashes, extraction manifest and transform receipts.

Where useful, map to Darwin Core occurrence/event terms, Ecological Metadata Language (EML), and source-specific sensor/observation APIs. Retain raw source fields and mappings; do not claim full standards conformance from a partial adapter.

## 5. Data federation and joins

- Prefer source references and reproducible extraction over uncontrolled bulk replication.
- Every extract must pin dataset DOI/key, version, retrieval timestamp, query/filter, terms, source record count, file bytes and SHA-256.
- Every transform records code commit, config, units, CRS, taxonomic mapping, row counts and discarded/ambiguous records.
- Join by stable record IDs whenever possible. Spatial-temporal joins require a declared distance/time tolerance and output match ambiguity / unmatched rates.
- Do not convert approximate spatial proximity into organism identity, plant identity or causal exposure.
- Separate the sampling unit from independent unit. Farms, apiaries, sites and landscapes are often clusters; images, specimens, bees, trees, racemes, traps and sensor rows may be nested.
- Apply per-source privacy and sensitivity rules. Generalize threatened-species and private farm coordinates where required.
- Do not ingest controlled health, conservation or personal data without authorization.

## 6. Benchmark gates (targets, not achieved)

| Gate | Candidate target | Required negative control |
|---|---|---|
| Source traceability | 100% of materialized extracts resolve to a custodian, dataset ID/version and terms | DOI resolves to a different object/version |
| Byte integrity | 100% of files used in a published result have SHA-256 and immutable manifest | file changed in place or mirrored with different bytes |
| Semantic provenance | 100% of records declare modality/basis/evidence class | occurrence promoted to interaction/function |
| Spatiotemporal integrity | 100% transformations preserve units, CRS, timezone and stated precision | degrees vs metres; UTC vs local; DST/calendar ambiguity |
| Join integrity | Report unmatched and ambiguous matches for every join | nearest neighbour silently treated as same organism/site |
| Access/privacy | 0 restricted/sensitive records used without authorization | protected locality / clinical identifier leakage |
| Independence | 100% reports identify independent clusters and nested units | racemes/sensor rows counted as independent farms |
| Reproduction | Clean extraction reproduces row counts and hash set, or upstream change is disclosed | upstream dataset version updated without receipt |

These are engineering integrity gates, not evidence that any dataset is unbiased, representative or causally informative.

## 7. Architecture / ownership

- REL-ECO-001 owns evidence-class, provenance and evaluation conventions.
- REL-ECO-002 owns temporal-network snapshots once #14536/#14538 are resolved.
- POLL-FUNC-001 owns pollinator event/function schemas; POLL-RING-001 owns comparative monitoring benchmark.
- SA-MAC-REPRO-001 owns the Limpopo macadamia original-data reproduction.
- VECTOR-STEWARD / VECTOR-TRIAL own vector health/ecology / clinical evidence separation.
- symthaea-earth-system remains the owner for environmental-driver interfaces.
- Reuse the existing data and observation systems at sources. Do not create a duplicate ecological database, graph DB, taxonomic authority or causal platform.

## 8. Non-goals

No mass download, no scraping restricted systems, no public release of sensitive coordinates or personal health data, no assumption of common licence, no causal claim from occurrence co-location, no new data lake, no intervention recommendation and no field-efficacy claim.

## References

- SANBI-GBIF: https://www.sanbi-gbif.org/
- BODATSA GBIF IPT release / CC BY 4.0: https://ipt.sanbi.org.za/iptsanbi/resource?r=brahms_online
- SABAP2 GBIF dataset: https://www.gbif.org/dataset/906e6978-e292-4a8b-9c39-adf6bb0f3323
- FBIS: https://freshwaterbiodiversity.org/pages/about_us/
- SAEON Observations API: https://observationsapi.saeon.ac.za/
- SAEON Observations Monitor: https://observationsmonitor.saeon.ac.za/
- EFTEON: https://efteon.saeon.ac.za/
- SANParks BIMS: https://bims.sanparks.org/pages/about_us/
- National Vector Control Strategy 2023–2027: https://www.health.gov.za/wp-content/uploads/2024/07/National-Vector-Control-Strategy-2023-2027-signed.pdf
- Linked work: #14503, #14504, #14541, #14546

