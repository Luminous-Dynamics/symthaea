# REL-ECO-001 — Benchmark preregistration v1

**Date:** 2026-12-17  
**Status:** proposed preregistration; not yet frozen for confirmatory runs  
**Applies to:** relational ecology observations, network dynamics, ecological forecasts and intervention evaluation.

## 1. Scientific questions

1. Does representing realized interaction links and their strengths improve held-out forecasts of ecological function over abundance-only or static-network baselines?
2. Can a model distinguish topological rewiring (who interacts with whom) from strength rewiring (how strongly an existing interaction occurs)?
3. Can host–parasite models separate host resistance, host tolerance, parasite reproduction and pathogen burden?
4. Can intervention comparisons identify target benefit while detecting transferred non-target harm?
5. How does sampling effort and imperfect detection change the apparent network and inferred rewiring?
6. For each target, site and horizon, what is the empirically supported forecast limit relative to declared reference forecasts and decision tolerances?

## 2. Benchmark families and primary endpoints

| Family | Primary endpoint | Secondary endpoints |
|---|---|---|
| Observation / taxonomy | Taxon- and interaction-level precision, recall, calibration and abstention | False non-detection rate, taxonomic resolution, human review burden |
| Network topology | Held-out edge log score / AUPRC where labels support it | Edge gain/loss, Jaccard turnover, topology change, link persistence |
| Interaction strength | Held-out predictive score for positive interaction strength | Calibration, strength-change error, uncertainty by interaction class |
| Host–parasite | Joint predictive score for host and parasite trajectories | Host resistance/tolerance, parasite reproduction, pathogen burden, fitness |
| Ecological forecast | CRPS or appropriate proper scoring rule vs strongest reference | Skill vs reference, calibration, interval coverage, forecast limit by lead time |
| Intervention | Preregistered treatment × time effect on primary biological/ecological endpoint | Non-target effects, cost, reversibility, resistance evolution, recovery time |

Do not use simple accuracy as the only ecological metric. For sparse interaction networks, report prevalence, precision-recall and calibration; ROC-AUC alone can look deceptively good. If the benchmark has positive-unlabelled edges, do not treat every unrecorded link as a true negative.

## 3. Forecast-limit framework

For each forecast task, estimate and report separately:

- **Relative forecast limit:** the lead time at which the forecast no longer outperforms a declared reference (e.g. persistence, seasonal climatology, or the strongest simple baseline), using a skill score.
- **Absolute forecast limit:** the lead time at which error exceeds a preregistered decision tolerance tied to a real management use.
- **Potential forecast limit:** a model-conditional upper bound estimated in a perfect-model / synthetic oracle setting, with the limitation clearly stated.

Use ensemble forecasts where stochasticity and parameter uncertainty warrant them. Score distributional predictions, not just means. Report the distribution of forecast limits across initializations, sites, taxa and seasons, not just a mean. These distinctions follow the published ecological forecast-limit framework (Wesselkamp et al., 2025).

## 4. Reference-model ladder

The benchmark must select applicable comparators per task rather than force all models into every task.

- **B0:** no-change / persistence.
- **B1:** seasonal-naive or climatological reference.
- **B2:** GLM/GLMM or occupancy / detection model where data structure and assumptions fit.
- **B3:** state-space / dynamic occupancy or hierarchical time-series baseline.
- **B4:** mechanistic analytic model (existing `symthaea-ecology`) where its assumptions apply.
- **B5:** existing individual-based / evolutionary model (`symthaea-alife`) where individual decisions and inheritance matter.
- **B6:** proposed dynamic interaction-network or coupled model only when it earns complexity through held-out improvement.

Always disclose the best applicable baseline. A more complex method is not superior merely because it includes more variables or processes.

## 5. Data partitioning and leakage controls

- Random row-level splitting is prohibited for repeated observations from the same site, colony, transect, individual, or time series.
- Use temporal forward-chaining and spatially blocked holdouts.
- Keep entire sites, seasons, host populations or geographic regions out of the final confirmatory set when the research question is transfer.
- Prevent taxonomic identity, observer identity, site IDs, and repeated source records from becoming accidental labels for the target.
- Fit preprocessing, feature selection and calibration on training / calibration data only.
- Keep a calibration set separate from the final test set.
- Freeze dataset versions, licenses, source hashes, model versions, parameters, random seeds and evaluator before confirmatory execution.
- Report performance by taxon, habitat, season, data source, survey method and geographic stratum; no single macro-average may conceal a critical failure.

## 6. Causal intervention design

Choose the design in relation to intervention consequence, feasibility, ethical constraints and spatial interference:

1. randomized allocation where feasible and ethical;
2. replicated before-after-control-impact (BACI) or control-impact designs for spatial restoration;
3. matched controls and repeated pre-intervention measurements where randomization is infeasible;
4. observational causal methods only with explicit confounding assumptions and sensitivity analysis.

The experimental unit must match treatment assignment. If whole farms or landscapes receive the intervention, trees or individual observations inside a farm are not independent treatment replicates. Estimate power from baseline variance, cluster correlation, expected attrition and the minimum decision-relevant effect. Do not set a final farm count before this analysis.

Record implementation fidelity, treatment exposure, spillover, non-target taxa and ecological function. A completed intervention is not proof of ecological success.

A 2026 review of more than 8,500 conservation studies found that robust causal designs remain relatively rare and geographically uneven, with notable gaps in Africa. The programme should therefore pair methodological rigour with local researcher capacity, rather than simply importing a costly one-size-fits-all design.

## 7. Network observation rules

- Keep potential-interaction networks separate from realized-interaction networks.
- Keep observed, inferred, simulated and forecast edges in separate layers.
- Treat a non-detection as a survey result conditional on effort and detectability—not as proof that a link or species is absent.
- Compare networks only when spatial boundary, time window, taxonomic resolution, protocol and effort are compatible or explicitly adjusted.
- Report topology change and interaction-strength change separately.
- Estimate uncertainty in edge existence and edge strength.
- If a taxon was not observed, distinguish not sampled, sampled but not detected, and confirmed absent.
- Report temporal aggregation and resolution: aggregating across seasons can create artificial links or conceal phenological mismatches.

The 2025 perspective on network types shows that potential vs realized networks and species-level vs functional-group networks answer different questions; select the network representation based on the hypothesis, not convenience.

## 8. Confirmatory success criteria

A proposed model earns a superiority claim only when:
- it beats the strongest applicable baseline on a preregistered primary endpoint by a predeclared practical margin;
- uncertainty intervals support the improvement;
- it does not materially worsen critical strata or calibration;
- it remains robust under declared spatial / temporal transfer tests;
- complexity and data requirements are disclosed;
- an independent evaluator reproduces the result from frozen artifacts.

A negative or null result is a valid output. Do not keep changing metrics, seeds, holdouts or outcome definitions after seeing the confirmatory result.

## 9. Stopping / claim rules

- Out-of-domain or missing critical input → Unknown / Indeterminate.
- Uncalibrated forecast → no action recommendation based on its probability alone.
- Non-target harm unmeasured → intervention outcome incomplete, not assumed safe.
- No independent field evidence → synthetic/software qualification only.
- No authorization → no biological intervention.
- No result may convert ecological relationships into permanent moral labels or classify people as pests / parasites.

## 10. Key references

- Wesselkamp et al. (2025), ecological forecast limits: https://doi.org/10.1111/2041-210X.70049
- Niquil et al. / review (2026), dynamic ecological network rewiring: https://www.nature.com/articles/s44358-026-00159-9
- Tailoring interaction network types (2025): https://www.nature.com/articles/s44358-025-00056-7
- Staples et al. (2026), conservation study designs: https://doi.org/10.1111/1365-2664.70478
- GloBI versioned data and original dataset attribution: https://www.globalbioticinteractions.org/data
- 2026 Varroa treatment strategy comparison: https://doi.org/10.1002/ps.71364
- 2026 Varroa treatment-history / resistance paper: https://doi.org/10.1002/ps.71341
- 2025 African Apis DBR-associated variants: https://doi.org/10.1016/j.jip.2025.108276
- 2026 Californian hybrid honey bee field study: https://doi.org/10.1038/s41598-026-45759-9
