# POLL-RING-001 — Independent pollinator-monitoring ring trial

**Version:** 0.1.0  
**Status:** proposed protocol and benchmark manifest; no field trial or model evaluation performed  
**Tracking issue:** #14541  
**Related work:** POLL-FUNC-001 (#14526 / PR #14528), REL-ECO-001 (#14495 / PR #14496), SA-MAC-REPRO-001 (#14503 / PR #14519), STRESS-CASCADE-001 (#14532 / PR #14533)  
**Owner:** `symthaea-ecology` research programme

## 1. Why a ring trial

The field is advancing along two different axes:

1. Automated cameras and other sensors can collect many more observations at lower marginal observation cost.
2. Ecologists still need to know whether the observed signals represent real organisms, distinct visits, realized interactions, pollen transfer and plant reproductive function.

These are not interchangeable achievements. POLL-RING-001 evaluates the entire chain and its operational cost, with independent site/device/season holdouts.

The intended paradigm shift is **from leaderboard accuracy to independently replicated evidence utility**: a monitoring system should earn trust by showing when its output is calibrated, transferable and useful for estimating a declared biological endpoint—and should abstain when it lacks evidence.

## 2. Literature baseline and what it does not establish

### AutoPollS (2026)

Smith et al., *Methods in Ecology and Evolution*, DOI [10.1111/2041-210X.70304](https://doi.org/10.1111/2041-210X.70304), publish the AutoPollS code, data and image dataset at [Zenodo 10.5281/zenodo.19360800](https://doi.org/10.5281/zenodo.19360800), with installation and implementation notes in [Crall-Lab/Autopolls](https://github.com/crall-lab/autopolls).

Its field validation spans sunflower, alpine meadow and apple orchard systems. The full field pipeline reported F1 values of 0.67 (sunflower), 0.62 (alpine meadow) and 0.62 (apple). After on-device edge filtering, retained recall was 0.83, 0.77 and 0.78 respectively, with approximately 95% lower image storage; post-filter offline detection precision was 0.61, 0.80 and 0.82. Field classification accuracy was 88%, 89% and 76% across those sites, while Apis/Bombus classification exceeded 95%; smaller / less common solitary bees and other insect groups were harder to detect or classify.

The paper also reports much higher curated-image test results: the on-device YOLOv11n detector reached F1 0.929, the offline YOLOv11l detector F1 0.956, and the 424-class EfficientNet classifier F1 0.95 on their respective prepared test datasets. These are not interchangeable with full field-pipeline F1 or cross-country external validation. This distinction is central to our benchmark: curated test metrics, field detection, field classification and taxon-specific recall must appear as separate rows.

The reference hardware is a Raspberry Pi 4B (2 GB RAM or greater) with four 5 MP USB cameras; the edge model takes about 1.1 s per processed image on the Pi CPU and the four-camera acquisition/inference cycle is approximately 6 s per camera. A Coral Edge TPU is optional. These are reference deployment details, not universal power/cost measurements. All figures are task-, site- and hardware-specific and must not be compared to different splits, labels or device budgets.

The paper describes an internal image training/validation/test split, and its threshold calibration uses a five-fold cross-validation / bootstrap procedure on the sunflower dataset before applying the selected thresholds to alpine meadow and apple. This is a useful cross-context threshold transfer test, but it is not a whole-country / whole-farm prospective holdout. The paper also reports that 924 AutoPollS-generated images were added to detector training/validation/test data, while 4,590 images from separate cranberry, apple and wildflower field studies were added to classifier training. POLL-RING records these training-data and threshold-calibration details so its reproduction can be faithful and data leakage / context familiarity can be assessed precisely.

The published field reference labels were generated initially by one investigator and reviewed by at least one additional researcher. Bounding boxes were only drawn for insects above a 120 × 120 pixel area threshold and not substantially occluded; ants, gnats, spiders and other taxa outside the model's target groups were excluded, and some groups were aggregated to higher taxonomic ranks. Therefore the benchmarked field scores describe the paper's defined visible target set, not all insects, all pollinators or all possible visit conditions. POLL-RING adds a separate blind multi-annotator reference panel, taxonomic uncertainty and small/occluded/rare-taxon audit strata.

The authors report sampling frequencies around 0.2–1 Hz depending on configuration and state that manual validation is still needed to establish whether this cadence captures flower visits reliably. POLL-RING therefore adds a temporal-capture sensitivity task: measure missed short visits, event-boundary uncertainty and cadence-dependent count bias against synchronized manual observation. This is a distinct design question from image classification accuracy.

POLL-RING adds cluster-level external tests: leave out the whole farm/site, season, device, host plant or country. It must first reproduce the paper's stated evaluation as a faithful baseline, not silently alter its split and call that a reproduction.

### SEPPI multi-country camera work (2026)

Lienora et al., *Towards automatic assessment of pollinator biodiversity*, DOI [10.3897/aca.9.e220297](https://doi.org/10.3897/aca.9.e220297), is a conference abstract describing an eight-country initiative. Its Latvian pilot reported four functioning cameras and over 400,000 images from standardized daytime windows. The authors explicitly identify wind-triggered false detections, repeated recordings of the same visitor, limits to species identification from images, bias toward common flowering hosts, and cross-country domain shift.

This is a strong motivation for inter-site evaluation, but the abstract is **not** evidence that a complete multi-country dataset is open or available for this benchmark. Dataset access, licences, metadata and ground-truth protocols must be verified before inclusion.

### Function-level pollination baseline (2025)

Gandara et al., *Agriculture, Ecosystems & Environment*, DOI [10.1016/j.agee.2025.109747](https://doi.org/10.1016/j.agee.2025.109747), test a crop-yield-based realized pollination index against a land-cover-based potential pollination index and pesticide use in a French agricultural landscape. This supports the need for function-oriented evaluation. It does not make yield a pollination-specific gold standard: yield also depends on weather, cultivar, irrigation, nutrients, disease, pests and management. Direct plant-level assays and design-aware statistical adjustment remain necessary.

### South African macadamia datasets

The 2023 and 2024 Limpopo macadamia packages are candidates for contextual external validation. They describe ten-farm settings and overlapping 2019–2020 periods. Farm/tree/raceme overlap has not yet been resolved. They must not be pooled or described as independent replications before the crosswalk in SA-MAC-REPRO-001 (#14503) has been completed.

### Multimodal biodiversity methods

A 2026 freshwater eDNA metabarcoding study reports high-frequency, multi-taxa detection from bi-weekly samples. This is a useful monitoring and cost-effectiveness comparator, not a direct pollinator-visit or pollen-transfer measurement. Molecular signals, image detections and acoustic events remain different evidence modalities with different spatial and temporal footprints.

## 3. The evidence ladder

Do not collapse these layers into one score or promote a record from one stage to the next without new evidence.

| Layer | What is measured | What it does not establish |
|---|---|---|
| E0 — operations | Device uptime, valid effort, field-of-view and weather context | Organism presence |
| E1 — event detection | Candidate insect / motion event | Correct organism or unique individual |
| E2 — taxonomy | Lowest defensible taxonomic rank and confidence | Interaction or function |
| E3 — visit | A taxon is recorded visiting a declared plant/flower | Stigma contact or pollen transfer |
| E4 — contact | Directly observed contact with relevant floral structures | Compatible pollen deposition |
| E5 — pollen | Pollen deposition / pollen identity / load using a declared assay | Fertilization or fruit set |
| E6 — plant outcome | Seed, fruit, nut set, quality or reproductive endpoint using declared units and controls | Exclusive causal attribution without a valid design |

A sensor may support E1–E3. E4 requires validated contact evidence. E5 requires a pollen assay or an independently validated measurement. E6 requires plant outcomes and an appropriate design. The sensor must not be credited for E5/E6 merely because its detections correlate with them in a convenient sample.

A camera record is an event, not a unique individual. Repeated detections of one visitor are not independent individuals. An unresolved taxon should remain unresolved rather than be forced to species.

## 4. Sampling hierarchy and independent units

Record the complete hierarchy where relevant:

`country → region → site → farm → block / plot → device / observer → plant individual → flower / raceme → event`

Repeated frames within a camera burst and repeated flowers on a plant are nested observations. They do not increase the number of independent farms or sites.

- The treatment-assignment unit governs causal treatment inference.
- The cluster (farm/site) governs generalization to new production landscapes.
- The plant / flower / raceme unit governs the declared plant-level response.
- The event / frame unit governs event detection only.

Every report must show the number of independent farms/sites, the number of plants, the number of devices and the number of events separately. Cluster bootstrap or hierarchical uncertainty must respect that structure. With few farms, wide uncertainty is a finding, not something to hide with row-level resampling.

## 5. Independent reference / annotation protocol

1. Freeze a versioned annotation guide before test-set evaluation.
2. Have at least two trained annotators independently label each test subset; keep adjudication separate from first-pass labels.
3. Use expert-confirmed specimens / non-destructive vouchers / molecular verification where lawful and appropriate. Do not require lethal collection merely to score an image model.
4. Store the highest supported taxonomic rank, identification status, annotator disagreement and adjudication provenance.
5. Record when images cannot distinguish two taxa. Score hierarchical correctness at the lowest resolvable rank.
6. Maintain a blind test set not visible during training, threshold selection, local fine-tuning or model selection.
7. Publish inter-annotator agreement and adjudication rate. Expert disagreement is not automatically model error.
8. Do not treat a detection as a new individual unless persistent identity has independent validation.

Reference labels must not be generated by the candidate model being evaluated. Avoid circular labels, pseudo-label confirmation and test-set fine-tuning.

## 6. Benchmark tasks and metrics

### A. Sensor and observation quality

Report device uptime, valid observation hours, field-of-view validity, missing data, power use, temperature / weather context, data loss, camera movement, servicing time and maintenance interval.

### B. Event detection

Report event-level precision, recall, F1 and precision-recall AUC; false detections per valid camera-hour; missed events per manually adjudicated camera-hour; detection latency; and confidence calibration. Image-level metrics may be supplementary, not the sole score.

Explicitly evaluate wind-driven flower motion, shadows, rain, empty frames, non-target insects, occlusion, glare, low light, device shifts and off-angle flowers.

### C. Taxonomic identification

Report macro-F1 and class-wise precision/recall; hierarchical accuracy by rank; rare-taxon recall; confusion between similar groups; abstention rate; calibration; and performance by body size, taxonomic group, host plant, site, season and camera type.

Species-level assignment is correct only when supported by visible evidence or independent confirmation. A confident family-level output can be better than an unsupported species name.

### D. Event identity and repeated visits

Report false-split and false-merge rates, repeat-event matching precision/recall, identity uncertainty and track fragmentation. If the data cannot support individual identity, report visit events and do not estimate unique individuals.

### E. Plant–visitor interaction

Report plant–visitor link precision/recall and uncertainty on a declared observation panel. Keep potential and realized interactions separate. An unobserved pair is unassessed unless effort and protocol establish a survey non-detection.

### F. Functional outcomes

Evaluate direct pollen deposition, compatible pollen transfer and plant reproductive outcomes separately. For experimental contrasts, preserve treatment-assignment and plant nesting. Report outcomes with uncertainty intervals, sample sizes, missingness and the exact unit.

A model that predicts visitation cannot win the function task by being evaluated on visitation labels. A yield-based pollination proxy is evaluated as a proxy, with non-pollination yield determinants disclosed.

### G. Calibration, abstention and domain shift

Report Brier score, reliability diagrams, calibration slope/intercept and ECE with uncertainty; class-wise risk–coverage curves; out-of-distribution detection; and performance changes under held-out sites, farms, seasons, devices, plant hosts, countries and taxonomic strata.

### H. Operational and economic value

Report:
- kWh / 100 valid camera-hours;
- storage GB / valid camera-hour;
- human review minutes / 100 candidate events;
- uptime and recovery from outage;
- cost per expert-verified event;
- cost per independently verified functional endpoint;
- maintenance visits / device-month;
- data transmission requirements and offline resilience.

Costs must include hardware, deployment, replacement, field labour, annotation, compute, connectivity and maintenance. Compare on the same geography, currency year and service level.

## 7. Reference model ladder

- **B0 — human baseline:** fixed-effort expert transect / observation with declared protocol.
- **B1 — camera baseline:** reproduce the public AutoPollS pipeline on the appropriate data split and task.
- **B2 — adjudicated hybrid:** camera output plus blind expert adjudication and conventional survey.
- **B3 — context-aware detector:** explicit effort, weather, plant phenology, field-of-view and sensor-health covariates.
- **B4 — function-grounded model:** B3 plus direct plant-function assays and design-aware outcome model.
- **B5 — multimodal model:** add acoustic, molecular, habitat or other modalities only when they supply independent evidence and improve held-out quality.
- **B6 — ecological temporal model:** add interaction/network or dynamical modelling only when it improves calibration, forecast value or decision quality over the strongest applicable lower-level baseline.

A more complicated model is not automatically better. Complexity must improve a declared endpoint under a frozen external holdout and a proper scoring / utility measure.

## 8. Data partitioning and leakage controls

Primary evaluation partitions groups, not rows.

- **External holdout:** entire farm/site or country is held out.
- **Temporal holdout:** later full season/year is held out.
- **Device holdout:** device unit / firmware / optical configuration is held out.
- **Host-plant holdout:** a plant species or cultivar not used for training is held out.
- **Taxon holdout:** report generalization to taxonomic groups not represented or sparsely represented in training.
- **Prospective holdout:** the strongest test: future data collected after model and thresholds are frozen.

No image burst, video segment, plant, camera, farm, observer, date or near-duplicate may appear across train and test in a way that leaks identity or context. Use cryptographic hashes plus perceptual duplicate detection. Record any permissible local calibration as a separate adaptation track; report both zero-shot and adapted results.

## 9. Preregistered target ranges (aspirational)

These are candidate targets, not achieved outcomes. Final thresholds require a pilot, independent-unit counts, class prevalence and power analysis.

| Dimension | Candidate target | Guardrail |
|---|---|---|
| Event detection | F1 ≥ 0.85; recall ≥ 0.90 on common target groups | Class-/site-specific intervals; false triggers / hour |
| Taxonomy | Macro-F1 ≥ 0.80 on preregistered resolvable groups | No forced species label; lowest defensible rank |
| Rare / small taxa | Recall ≥ 0.85 in permissive screening mode | Report confidence intervals and abstention |
| Calibration | ECE ≤ 0.05; Brier better than calibrated baseline | ECE alone is insufficient |
| High-confidence species calls | Precision ≥ 0.90 | Publish coverage and risk–coverage curve |
| Event identity | False split / merge ≤ 5% on validated track subset | No unique-individual claim outside validation |
| External transfer | ≤ 10 percentage-point macro-F1 drop on held-out domains | No hidden post-hoc fine-tuning |
| Function | Improve held-out function estimation vs strongest baseline | Must use directly measured functional endpoints |
| Operational | ≥ 95% reduction in storage at matched recall where edge filtering is used | Compare equal hardware / image budget |
| Decision utility | Improve uncertainty or functional endpoint per fixed field budget | Predefine minimum worthwhile improvement |
| Safety / honesty | 0 unsupported promotion from detection to function in the test suite | Critical negative controls must all pass |

Do not gate-release based on a single aggregate. A critical rare-taxon or site stratum regression must remain visible. A stretch target that cannot be attained without taxonomic overclaim or unsafe collection is rejected, not gamed.

## 10. Synthetic negative controls

The machine-readable manifest specifies cases for: wind/vegetation motion; duplicate frames / repeated visitors; small rare taxon under-representation; taxonomic ambiguity; non-flowering and empty views; missing effort / power outage; camera shift / weather domain shift; unassessed plant–visitor dyad; visitation incorrectly promoted to pollen deposition; pollen presence incorrectly promoted to reproductive success; row-level train/test leakage; and yield confounding.

Synthetic cases test software behavior and evaluator integrity. They are not evidence of field efficacy or biological representativeness. The confirmatory benchmark needs blind external data and independent reference labels.

## 11. Data intake status

The companion `poll-ring-data-intake-v1.csv` separates:
- open research artifacts with public landing pages;
- candidate initiatives for which benchmark data access/licence are not verified;
- South African data whose records need exact version pinning and cross-dataset dependence analysis;
- complementary modalities that do not directly measure pollination function.

### Dataset artifact provenance and non-substitution rule

The article data-availability statement explicitly says the 2026 data, code and image dataset are available via Zenodo and AWS (DOI `10.5281/zenodo.19360800`). The article page confirms the DOI and the Zenodo/AWS availability statement, but direct lookup of the exact Zenodo record/API did not resolve during this research pass, and the article's visible statement does not expose an AWS bucket or object path. Tracking issue #14546 records the intake blocker.

Two older Zenodo records are discoverable and described as **code-only archives**:
- DOI `10.5281/zenodo.17759036`: `AutoPollS_code_V1.1.zip`, 6.3 GB, published 29 November 2025, described as on-edge and offline-analysis software.
- DOI `10.5281/zenodo.18868097`: `AutoPollS_code_V1.7.zip`, 1.1 GB, created 4 March 2026, described as on-edge and offline-analysis software.

Neither is evidence that the corresponding archive contains the 2026 paper's image dataset or reference labels. The benchmark explicitly forbids substituting either code archive for DOI 19360800 without a verified provenance/version relationship. No archive or raw image was downloaded in this research increment. Resolve the exact record, file list, license, checksums, AWS mirror path and code/weights/dataset relationships before reproduction or reuse.

The AutoPollS GitHub source has also been pinned for code inspection: `Crall-Lab/Autopolls` main at commit `12103288c0fa085d1a867fe7c42dd09d7bd0d706` (latest commit retrieved, 4 June 2026), with root README blob `ebc13bb99751f76fc6e4ffa59c80eed3111c098c`. The README describes a May 2026 Raspberry Pi 4B setup. No root `LICENSE` file was found in the checked paths, so package-level code and model-weight licences must be verified before reuse. The paper cites Zenodo DOI `10.5281/zenodo.19360800` for data, code and images, but exact record/version metadata, file list, bytes and record licence were not verified or acquired in this execution. Earlier code-only Zenodo records must not be substituted for the paper-cited dataset record without an explicit provenance decision.

No raw dataset is claimed to be downloaded, hashed, curated, annotated or independently reproduced in this PR.

## 12. Architecture and ownership

- POLL-FUNC-001 (#14526) owns pollinator-event and plant-function record schemas.
- REL-ECO-001 owns evidence class, provenance and the broad relational ecology benchmark.
- REL-ECO-002 owns temporal interaction snapshots and comparison semantics once #14536/#14538 are resolved.
- SA-MAC-REPRO-001 owns the macadamia raw-data and original-analysis reproduction.
- POLL-RING-001 owns intercomparison protocol, reference ladder, split discipline and independent scoring.
- Existing `symthaea-ecology` owns analytic ecological baselines; existing ALife/Futures owners are reused only where simulation ground truth or observation-firewall behavior is required.

No new classifier framework, database, ecology solver or sensor product is created here.

## 13. Phased execution gates

**Gate 0 — source pinning:** record exact dataset version, licence, source-code commit, hashes and annotation protocol. A paper DOI is not an acquired dataset.

**Gate 1 — faithful benchmark reproduction:** reproduce public AutoPollS metrics on the published task/split; record any deviations; no superiority claim.

**Gate 2 — independent intercomparison:** same physical observations assessed by sensor, conventional expert survey and reference annotation, with blind adjudication.

**Gate 3 — functional validation:** link a preregistered subset to direct pollen and plant reproductive measures using valid experimental units and controls.

**Gate 4 — external transfer:** hold out whole farms/sites/seasons/devices/hosts and publish all subgroup results.

**Gate 5 — decision value:** establish whether monitoring improves functional endpoint estimation or reduces uncertainty at fixed budget, before claiming operational value.

Each gate is independently reportable; passing Gate 1 does not imply Gate 3 or Gate 5.

## 14. Non-goals and claim ceiling

No universal pollinator-health score; no assertion that more visits always mean better pollination; no intervention recommendation; no pesticide exposure trial; no pathogen challenge; no protected-species collection without permits; no gene drive or organism release; no claim of farm-scale causal impact from sensor counts; no field efficacy claim from synthetic fixtures.

## References

- Smith et al. (2026), AutoPollS, DOI: https://doi.org/10.1111/2041-210X.70304
- AutoPollS data/code/images, DOI: https://doi.org/10.5281/zenodo.19360800
- AutoPollS implementation: https://github.com/crall-lab/autopolls
- Lienora et al. (2026), SEPPI pollinator monitoring abstract, DOI: https://doi.org/10.3897/aca.9.e220297
- Gandara et al. (2025), realized pollination index, DOI: https://doi.org/10.1016/j.agee.2025.109747
- Macher et al. (2026), eDNA biodiversity monitoring, DOI: https://doi.org/10.1016/j.ecolind.2026.115316 (freshwater / multi-taxa comparator, not pollination gold standard)
- POLL-FUNC-001: #14526
- SA-MAC-REPRO-001: #14503
