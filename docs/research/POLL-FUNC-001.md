# POLL-FUNC-001 — Pollinator sensing-to-function benchmark

**Version:** 1.0.0  
**Status:** proposed contract and synthetic benchmark; no new field data or classifier trained  
**Owner:** `symthaea-ecology` research programme  
**Tracking issue:** #14526  
**Dependencies:** REL-ECO-001 (#14496), temporal network diagnostics (#14502), Limpopo macadamia reproduction (#14503)

## Executive decision

The target is not a species classifier in isolation. It is a traceable evidence chain from sensor signal to taxon, observed behaviour, interaction, pollen transfer and plant reproductive outcome.

A detected bee is not automatically a flower visitor. A visitor is not automatically an effective pollinator. A stigma contact is not proof of compatible pollen deposition. A pollen grain is not automatically viable or conspecific. A crop outcome is not automatically attributable to an insect observation without an appropriate experimental design.

POLL-FUNC-001 therefore defines separate evidence layers and independent measurement units. It reuses REL-ECO-002 for the temporal interaction network; it does not add another graph engine or database.

## State of the art and honest comparison

### AutoPollS (2026)

Smith et al., *AutoPollS: A tool for automated monitoring of pollinators using deep learning*, Methods in Ecology and Evolution, DOI 10.1111/2041-210X.70304, established a practical modular pipeline:
1. field image capture;
2. low-compute on-device insect filtering;
3. offline object detection;
4. offline taxonomic classification with manual checking.

The system used Raspberry Pi hardware, up to four cameras, and a two-stage edge/offline architecture. On-device filtering reduced stored image volume by about 95% while retaining recalls of 0.77–0.83 in the three tested systems. Final field F1 was 0.62–0.67 across sunflower, alpine meadow and apple; offline detection precision was 0.61–0.82; overall classification accuracy was 76–89%. Apis mellifera and Bombus classification exceeded 95% in those deployments, while smaller / less common solitary bees had more false negatives and misclassifications.

The important lesson is not that the baseline is weak. It is that curated-image accuracy does not transfer uniformly to field observations, and a single threshold imposes a precision/recall/storage trade-off. A system that loses rare native bees to save storage can be operationally efficient but ecologically misleading.

### 2026 review evidence

A 2026 review of AI and participatory pollinator identification concludes that AI should augment rather than replace expert taxonomy. It also identifies spatial / taxonomic bias and expert-capacity constraints in citizen-science records.

A 2026 review of automated insect monitoring compares camera, acoustic, radar, infrared, optoelectronic, physical and biosensing approaches. It finds metrics and validation levels too heterogeneous for simple cross-paper rankings, and emphasizes field transfer, energy, connectivity, maintenance, representative datasets and operational cost. There is no universally best sensor.

### Crop-level interpretation

A 2026 review and FAO yield reanalysis reports limited evidence for a global pollinator-driven yield slowdown *to date*, despite documented pollinator decline and local/regional pollen limitation. That is not evidence that pollinator declines are harmless; it means global agricultural yield trends can be buffered by management, crop breeding and other changes. Our benchmark should measure local ecological function rather than assert a universal yield crisis.

### South African starting point

The Limpopo macadamia studies in #14503 provide a concrete historical system with pollinator visitation, pollination treatments, nut-set outcomes, arthropod observations and bat activity. Their ten-farm structure must be preserved. The old data are not current monitoring and visitation counts do not independently measure pollen deposition.

## Evidence ladder and typed claims

The following stages are deliberately non-equivalent:

| Stage | Permitted claim | Minimum evidence |
|---|---|---|
| E0 — signal | Something was recorded | Raw sensor record, active sampling interval, sensor provenance |
| E1 — organism detection | An organism is present in the image/audio/radar record | Detection annotation and uncertainty |
| E2 — taxonomic identification | Taxon or broader group assigned | Expert-reviewed reference label or validated model with abstention |
| E3 — visitation | Organism landed on / visited the flower | Event-level visual or direct observer record, defined flower and observation window |
| E4 — contact behaviour | Anther or stigma contact observed | Visible/direct contact evidence; contact type distinguished |
| E5 — pollen delivery | Pollen deposited on a stigma | Direct stigma pollen measurement, compatible pollen evidence or another validated direct assay |
| E6 — plant function | Fertilization / fruit / nut / seed outcome | Outcome measured at the declared raceme/tree/plot unit with treatment and design provenance |

These are not a forced monotone chain: some methods directly measure later outcomes without every intermediate stage. The rule is that no claim may be promoted without its own evidence. The schema records event evidence and functional measurements separately.

## Data and architecture

- `pollinator-event-v1.schema.json` specifies sensor event observations and their provenance. It records only observed / model-detected event stages; a sensor gap belongs in the survey-effort ledger, not as a fake event.
- `pollination-function-measurement-v1.schema.json` records separately measured pollen, fertilization and plant outcomes at explicit experimental units. Fractions require numerators and denominators. Model-estimated outcomes require a model reference.
- Functional outcomes may link to supporting event IDs, but a linked visit does not itself establish attribution or causality.
- REL-ECO-002 holds time-varying typed network snapshots and their detection semantics.
- REL-ECO-001 holds the broader evidence and benchmark governance contract.
- Mycelix can later anchor consent, ownership, license, provenance and immutable audit receipts; it does not decide biological truth by consensus.
- Symtropy can later replay synthetic and physical intervention scenarios; a simulation remains distinct from measurement.

No new ecology solver, classifier, graph database or field-data lake is proposed in this increment.

## Sensor portfolio — choose by question, not fashion

| Modality | Best use | Important failure mode / limit |
|---|---|---|
| RGB still / video | Flower landing, contact behaviour, insect morphology | Occlusion, lighting, blur, small taxa, crop / flower obstruction |
| Acoustic | Activity / flight patterns where validated | Species-level attribution may be weak; background noise and overlapping sources |
| Weather / operative temperature | Interpret detection/activity across microclimates | Sensor placement and calibration bias |
| Manual timed transects | Taxonomic verification and field context | Observer effects, limited temporal coverage |
| Pollen-load microscopy / metabarcoding | Pollen carried by visitors, taxonomic pollen signal | Pollen DNA is not direct proof of deposition on the receptive stigma or successful fertilization |
| Stigma pollen sampling | Direct pollen delivery / quantity / quality | Destructive sampling, timing and species-specific protocols |
| Pollen-tube / fertilization assays | Downstream reproductive mechanism | Specialist lab process and species-specific validation |
| Nut / fruit / seed set | Plant outcome | Confounding from weather, water, nutrition, pests, crop load and treatment design |

The first practical system should be a modest, calibrated, multi-modal field design. Add a sensor only if it reduces a named uncertainty or improves a decision endpoint.

## Model evaluation protocol

### Data splits

- Hold out entire farms / sites for transfer.
- Hold out entire seasons / bloom periods for temporal generalization.
- Use a separate calibration set.
- Keep all images from a video burst, repeated event, flower, camera-day and individual (where known) within one split.
- Do not randomly split correlated frames into train and test.
- Report performance separately for body size, taxonomic rank, functional group, rarity, lighting, weather, occlusion, camera and habitat.
- Maintain an open-set class and an explicit abstain state.

### Reference baselines

- B0: manual observer counts and expert taxonomic identification.
- B1: fixed-threshold classical CV / single detector.
- B2: AutoPollS-style edge filter plus offline detector/classifier.
- B3: current best locally trained single-stage or two-stage CV model, tuned on training/calibration sites only.
- B4: proposed multi-modal / uncertainty-aware system.
- B5: direct pollen / plant-outcome reference for functional endpoints.

A more complex multimodal system only wins if it improves held-out ecological or operational endpoints over the strongest applicable baseline.

## Benchmark dimensions and metrics

1. **Detection:** event precision, recall, macro-F1, PR-AUC, false-negative rate, missed-insect rate, counts per active sensor-hour.
2. **Identification:** per-taxon precision/recall/F1, hierarchical taxonomic distance, calibration (ECE/Brier/log loss), open-set detection, abstention coverage-risk and human adjudication burden.
3. **Event inference:** landing/contact precision and recall, visit-duration bias, inter-event timing error and observer agreement.
4. **Pollination function:** calibration and error against stigma pollen quantity / conspecific fraction / viability where measured, plus downstream nut/fruit/seed outcomes with cluster-aware designs.
5. **Transfer:** leave-one-farm-out, leave-one-season-out and cross-crop/site evaluation.
6. **Operations:** data reduction, energy per sensor-day, uptime, failure / maintenance rate, sensor-day cost, network bandwidth, human review minutes per 1,000 events.
7. **Ecological completeness:** sensitivity by rare/common taxa, native/managed taxa, body size, functional group and taxonomic uncertainty; report taxa the model cannot identify.

Do not rank model performance using overall accuracy alone under class imbalance.

## Proposed stretch targets (not results)

These are challenge targets to be checked after pilot prevalence, sensor geometry and expert ground truth are characterized:

- Field-domain macro-F1 >= 0.80 for adequately represented taxonomic strata, compared with AutoPollS's reported field F1 of 0.62–0.67.
- Rare-taxon permissive screening recall >= 0.90, with abstention / human review rather than forced labels.
- Expected calibration error <= 0.05 on held-out sites/seasons, with per-class calibration reported.
- >= 95% image-storage reduction while retaining >= 0.90 recall on the preregistered target set; if rare-taxon recall degrades, use separate thresholds or retain raw samples.
- Sensor uptime >= 95% over a declared deployment window, with energy, maintenance and costs per sensor-day published.
- Expert-reviewed evaluation labels for every taxon-specific claim; rare taxa cannot be treated as absent because no model prediction was emitted.
- Zero unsupported E5/E6 claims: effective pollination and plant outcome require their own direct measurement and design evidence.

Targets must be preregistered before confirmatory evaluation. Do not tune them after seeing the final holdout results.

## Human-in-the-loop and open-set policy

- High-confidence common taxa may be automatically assigned only within a calibrated operating region.
- Low-confidence, rare, novel or conservation-sensitive taxa go to an expert queue or remain unresolved.
- Model suggestions are retained separately from expert-confirmed identity; the original label is never overwritten.
- Geography can inform a prior but must not override visual/molecular evidence; range maps are not a taxonomic oracle.
- An out-of-distribution sample triggers abstention and possible dataset expansion, not a forced nearest-class label.

## Macadamia reproduction and prospective bridge

The 2019–2020 Dryad datasets (#14503) support historical reproduction if the exact Dryad versions and author scripts are pinned and downloaded. They can help compare visitation, pollination treatments and nut set. They do not by themselves provide modern sensor ground truth.

Any prospective macadamia work requires separate landowner permissions, expert/bee-health and research review, a preregistered design, repeated farms/trees/racemes, direct stigma pollen measurements and downstream nut-set / quality outcomes. The farm is the clustering unit for farm-level landscape factors; individual racemes are not independent farms.

## Acceptance gates

- Versioned source data, raw sensor files, annotation guide, hashes, license and provenance are complete.
- A predeclared manual/expert ground-truth sample is independently double-annotated, with inter-rater agreement reported.
- Model outputs are scored by whole site/season holdouts.
- Missing captures / non-detections / unassessed periods are never represented as ecological absence.
- Every performance report discloses prevalence and confidence threshold.
- Direct pollen and plant outcomes are analysed at the correct experimental unit.
- All target metrics include uncertainty intervals and per-stratum results.
- An independent reviewer can rerun the inference and scoring pipeline.

## Non-goals

No blanket eradication, pesticide recommendation, inferred crop-yield attribution from a classifier, public disclosure of sensitive species locations, or claim that an insect image proves pollination.

## References

- Smith et al. (2026), *AutoPollS: A tool for automated monitoring of pollinators using deep learning*. https://doi.org/10.1111/2041-210X.70304
- Spiesman (2026), *Automating pollinator identification using artificial intelligence and participatory science*. https://doi.org/10.1016/j.cois.2026.101564
- *Automatic insect identification, counting, and monitoring techniques: a review* (2026). https://doi.org/10.1002/ps.71365
- *Global agriculture shows limited evidence for a pollinator-driven yield decline to date* (2026). https://doi.org/10.1093/aob/mcag258
- REL-ECO-002 temporal network contract and tests: #14502
- Limpopo macadamia historical reproduction: #14503
