# Economic applications and benchmark plan — exact inference v1.7

## Scope and claim boundary

The exact inference module is a complementary structural-assurance layer, not a macroeconomic forecasting platform. It solves finite-state hard-support and weighted-marginal queries over an explicitly supplied factor model, under a declared induced-width resource budget. It does not estimate the model from data, identify causal effects, or produce calibrated forecasts without a separate observation, estimation and validation system.

## Industry context

### Moody's Analytics

Moody's publicly describes a global historical database with more than 600 million economic, demographic and financial series across 180+ countries. Its public economic forecast product describes 120+ country/subnational forecasts, a baseline plus ten alternative scenarios, a 30-year horizon and monthly updates; the global macroeconomic model covers 12,000+ series and roughly 95% of global activity. Those are major advantages in data breadth, forecast production, documentation, analysts and delivery infrastructure.

MTE should not claim to replace that platform. Its possible differentiation is an independently inspectable discrete-structure layer: exact feasible network support, query-specific projected marginals, latent shared regimes, and checkable execution receipts.

Source: https://www.moodys.com/web/en/us/capabilities/economic-data.html

### IMF and Dynare

The IMF's Flexible System of Global Models is a forward-looking semi-structural multi-region framework. A typical module covers 24 regions and evaluates monetary, financial, demand, supply, fiscal and international shocks. The IMF also documents a Global Projection Model and G3MOD multi-country forecasts. These are macroeconomic model systems with their own estimation, forecasting and scenario-analysis methods.

Dynare 7.0 documentation (March 2026) supports Markov-switching SBVAR and MS-DSGE declarations, multiple regimes, durations, restrictions on transition probabilities, and regime-dependent parameters. Markov switching is therefore established practice, not a novelty claim for MTE.

Sources:
- https://www.imf.org/en/publications/wp/issues/2016/12/31/the-flexible-system-of-global-models-fsgm-42796
- https://www.imf.org/-/media/files/publications/wp/2024/english/wpiea2024254-print-pdf.pdf
- https://www.dynare.org/manual.pdf

## Public empirical data candidates

### OECD ICIO 2026

The OECD 2026 Inter-Country Input-Output release covers 95 economies (83 countries plus 12 regions) and has regular tables for 1995–2024, including 2020–2024. It is suitable for an international production/value-chain structural benchmark. The extended release splits China and Mexico to model firm heterogeneity for GVC indicators.

Source: https://www.oecd.org/en/data/datasets/inter-country-input-output-tables.html

### Statistics South Africa — 2026 GDP benchmarking

Stats SA's 29 October 2026 rebasing publication lists Supply and Use Tables for 2018–2023. This is the priority national benchmark because it gives a South African accounting structure with a documented national-accounts framework. The 2026 publication's rebase and benchmarking metadata must be kept with the data. Review the specific download terms before redistributing any source or derived tables.

Source: https://www.statssa.gov.za/?PPN=Report+04-04-04&SCH=74595&page_id=1854

### EXIOBASE 3.11.2

The EXIOBASE release page lists version 3.11.2, published 1 October 2026. Its model spans 49 regions, 163 industries and 200 products, with environmental extensions. It is useful for adding energy, emissions, materials, land, water and other physical constraints to production networks.

Sources:
- https://www.xio-sa.com/resources?type=release
- https://www.xio-sa.com/

### Eora2

Eora2 describes a global MRIO time series covering 190 countries and 19,640 sectors, 1990–2024. Its access terms include an academic-use pathway tied to degree-granting institutions, so licensing and access conditions need review before adoption.

Source: https://www.eora.org/

## Accounting data must not be mislabeled as transition probabilities

An input-output or supply-use table contains monetary flows. It is not itself a probability transition matrix.

For a consistent intermediate-use matrix Z and gross output vector x, a technical-coefficient matrix may be constructed as

\[
A_{ij}=Z_{ij}/x_j
\]

(subject to the source's row/column convention). These coefficients describe input requirements per unit of output. They are not probabilities and need not sum to one.

Before constructing factors, preserve:
- industry/product classifications and concordance versions;
- domestic/import splits and rest-of-world handling;
- current/constant price basis and reference year;
- row/column orientation;
- valuation, margins, taxes and subsidies;
- balancing residuals and source revisions;
- missing, suppressed and imputed cells.

Markov transition probabilities require longitudinal observations of state changes or an explicit transition model. Static SUT/ICIO tables can inform network structure and dependence assumptions, but cannot by themselves identify household or firm transition probabilities.

## First empirical work programme

1. **South African accounting validation:** ingest the Stats SA 2018–2023 SUT workbook; reproduce source row/column totals, GDP identities and published aggregates; produce a versioned industry/product concordance and exact residual report.
2. **International supply-chain structure:** extract the OECD ICIO South Africa slice and major trading partners; construct an intermediate-flow network and import dependency indicators; reproduce official totals and selected TiVA/GVC aggregates where possible.
3. **Environmental extensions:** align a small EXIOBASE 3.11.2 subnetwork for energy/emissions/material accounts; keep monetary and physical units distinct.
4. **Population-state transition layer:** only after an appropriate longitudinal population/labour dataset and survey design are identified, estimate or bound transitions such as employed/unemployed/inactive/training. Keep household/worker observations privacy-preserving; do not infer individual identities or private ties from aggregate SUTs.
5. **Factor-model construction:** model uncertainty in concordances, supplier dependencies, shared macro regimes and missing links as explicit factor assumptions; distinguish observed constraints from elicited priors.
6. **Exact inference audit:** choose tractable subnetworks with at most about 20 binary uncertainties for exhaustive oracle tests; compare full exact model counts and projected marginals against brute force. For larger instances record induced width, factor table sizes and abstention outcomes.

## Benchmark suite and metrics

### Data/accounting correctness

- Published source aggregates reproduced within declared rounding tolerance.
- Supply/use balancing residuals and GDP identities reported in native units.
- No silent imputation or dropped sector.
- Concordance coverage, many-to-one mapping and unmapped shares reported.
- Monetary and physical accounts never mixed without an explicit conversion factor.

### Probabilistic correctness

- Exact agreement with full enumeration on small subnetworks.
- Hard-support recall and precision both 100% on exhaustive fixtures.
- Weighted marginal absolute error ≤ 1e-12 on well-conditioned oracle cases.
- Zero-prior/hard-feasible states remain distinct from hard-infeasible states.
- Markov transition rows sum to one; absorbing and unreachable states handled explicitly.
- For fitted models, out-of-sample log score, Brier score, calibration curves and interval coverage are reported. Do not use forecast accuracy metrics to evaluate exact inference itself.

### Computational performance

- Variable/state count, factor arity, primal and incidence graph widths.
- Compile time, query time, context count, changed-factor fraction.
- p50/p95/p99 latency and process peak RSS.
- Peak factor table and cache-hit/invalidation counts.
- Amortization break-even query count.
- Matched comparison with fresh elimination, ROBDD, and external solvers only on tasks with equivalent semantics.

### External solver tournament

Use the Model Counting Competition's MC/PWMC/PMC tasks and systems (e.g. d4, DPMC, ADDMC, Ganak, miniC2D/SDD) where the encodings preserve the same variables, projection set, weights and constraints. Include TDD and decdnnf_rs when their interfaces and supported operations match. Correlated factor-graph potentials must not be sent through a hard-only DIMACS export and reported as a weighted comparison.

Competition sources:
- https://mccompetition.org/2026/mc_description
- https://mccompetition.org/solvers/solvers

## Proposed targets (not industry standards)

- 100% exact agreement on solved exhaustive fixtures.
- Zero silent resource-limit truncations.
- Zero semantic confusion between accounting flows, probabilities, hard evidence and interventions.
- At least two independent real datasets with reproducible accounting reconciliation before empirical claims.
- At least two structured families where MTE beats a matched exact baseline by ≥2x in total repeated-query workload; 10x is a longer-term target only after larger and external benchmarks.
- Release every data manifest, classification concordance, model assumption, benchmark seed, solver version and hardware receipt.

## Strategic position

The realistic path is complementary interoperability: Moody's/IMF/Dynare-style systems supply macro forecasts and structural models; OECD/Stats SA/EXIOBASE supply accounting and network data; MTE adds exact finite-state support and query assurance where the model can be expressed within resource limits. A credible first win is a reproducible South Africa supply-network dependency audit with exact bounded local uncertainty and auditable provenance—not a claim to outperform global macro forecasting platforms.
