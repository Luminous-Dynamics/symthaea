# REL-ECO-001 owner and gap map

This note records a source-level architecture audit for REL-ECO-001. It is not a claim that the listed crates have been run or independently qualified in this task.

## Existing owners

### symthaea-ecology
Source files inspected:
- `crates/domains/symthaea-ecology/README.md`
- `crates/domains/symthaea-ecology/MODEL_CARDS.md`
- `crates/domains/symthaea-ecology/src/lib.rs`
- selected model implementations including competition, trophic transfer and SIR.

Existing analytic coverage includes logistic / Allee / delayed growth, harvesting, Lotka–Volterra and Rosenzweig–MacArthur interactions, competition, stage structure, metapopulations, branching extinction risk, SIR, resources, climate/moisture/nutrient coupling, succession, biodiversity summaries and trophic accounting.

Important boundaries already documented:
- biodiversity summaries are descriptive and lack taxonomy, phylogeny, trait, detection, effort and causal-interaction structure;
- many models are deterministic, homogeneous, reduced-order or fixed-parameter;
- network occupancy does not equal within-patch abundance or explicit movement;
- analytic models are oracles only where their assumptions apply.

### symthaea-alife
Source files inspected:
- `crates/domains/symthaea-alife/src/lib.rs`
- `genome.rs`, `population.rs`, `predator_prey.rs`, `encounter.rs`, `organism.rs).

Existing coverage includes agent-level perception/action, resource sharing, reproduction, mutation and a small heritable genome.

Critical boundary: `predator_prey.rs` explicitly states that prey removal and predator energy gain are correlated but not physically mass-conserving. It is an agent-based behavioural experiment, not a calibrated food-web model. Encounter scheduling is currently non-spatial. Preserve these statements in model cards.

### symthaea-futures-symtropy
Its `ObservationPolicy` trait separates scenario-specific GroundTruth and Observation types. The ground truth must remain private to the scenario layer; only the declared observation crosses the boundary. This is the right owner for hidden-state ecological forecast benchmarks.

### symthaea-earth-system
`COUPLING.md` specifies climate-driver provenance, elapsed time, temperature units, source model, uncertainty and validity intervals. Higher-level ecological adapters must preserve these rather than silently transform or discard them.

## Related existing issues to compose
- #7051 institutional ecology, switching, coexistence and lock-in.
- #6146 symbiotic infrastructure, bounded beneficial coupling and graceful degradation.
- #8016 evidence-gated environmental observation and selective intervention.
- #10852 empirical / normative separation.

## Gaps REL-ECO-001 should test before implementing

1. Context-bound observed interaction records with explicit evidence class and taxon uncertainty.
2. Imperfect detection, effort and observer effects in network construction.
3. Dynamic link strength and delayed rewiring under perturbation.
4. Host–parasite models that separate host resistance, tolerance, parasite reproduction and pathogen transmission.
5. Mutualism with saturation, partner dependence, resource trade-offs and possible destabilization.
6. Eco-evolutionary trait changes with explicit trade-offs and genetic diversity.
7. Multi-scale outcome accounting: individual, population, community and ecosystem-function effects.
8. Intervention comparison under non-target effects, resistance evolution, cost, reversibility and uncertainty.

## Implementation rule

Reuse existing analytic or agent-based owners. A new module must name the gap it closes, its mathematical or operational contract, validity domain, oracle / comparator, test corpus and owner. Do not add a second ecological solver, second population-genetics engine, second evidence store or second institutional-ecology model.
