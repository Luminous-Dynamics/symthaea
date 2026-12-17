# Gene-regulatory dynamics benchmark: integration proposal

## Purpose

This document defines the research boundary for integrating GeneGameBench ideas
with `symthaea-cell-foundry`. The first code contribution is a small deterministic
Boolean-network reference kernel. It is **not** a gene-network inference engine,
a biological simulator, or evidence of learning in living cells.

## Why this layer is needed

The Cell Foundry already contains bioelectric state, tissue dynamics, cell-state
encoding and experiment-planning components. A small Boolean regulatory-network
kernel provides a clean, explicit representation for one additional class of
mechanistic hypotheses. It should remain separate from the continuous bioelectric
model until there is an experimentally supported coupling model.

## Paradigm shifts

1. **From network diagrams to executable hypotheses.** A graph alone is not a
   mechanism. Each node needs an explicit local rule, input ordering, boundary
   condition and update schedule.
2. **From one inferred network to a set of plausible networks.** Different
   structures can be observationally or dynamically equivalent. Reports must
   preserve model uncertainty and decision-relevant disagreement.
3. **From generic random controls to function-uniform null models.** BoolForge
   (Kadelka & Coberly, *Bioinformatics*, 2026, DOI: 10.1093/bioinformatics/btag576)
   supports function-uniform Boolean-function generation under specified
   canalization depth/layer structure, bias, redundancy and topology constraints.
   Use that established implementation for controlled null ensembles rather
   than inventing a biased local generator.
4. **From static topology metrics to task-conditioned function.** Attractor
   counts, canalization and graph descriptors are explanatory variables, not
   intelligence scores. They must predict held-out task outcomes under matched
   budgets.
5. **From open-loop claims to causal perturbation.** A predicted phenotype is
   not an intervention result. Compare model predictions against randomized,
   measured interventions, retaining batch, instrument and missingness lineage.
6. **From a single winner to Pareto-qualified capabilities.** Report temporal
   prediction, intervention robustness, adaptation, memory, resource cost and
   lower-tail outcomes separately.

## Kernel contract in `boolean_network.rs`

- One named node and one local truth-table rule per node.
- Regulator ordering determines truth-table bit ordering and is never inferred.
- Synchronous updates read the pre-step state only.
- Sequential updates process a validated permutation and expose earlier updates
  to later rules in the same sweep.
- Optional per-transition node clamps are applied consistently and cannot be overwritten by a
  clamped node's local rule.
- Exact synchronous attractor enumeration is capped at 20 nodes. This is a
  correctness oracle for small fixtures, not a scalable algorithm.
- No implicit stochasticity, continuous concentrations, inferred interactions,
  biological calibration or cell-to-cell communication is included.

## External benchmarks and comparators

### Boolean function and network null models

Use BoolForge as the controlled generator. Factorial design should separate:

- topology family and degree sequence;
- local function family and canalizing depth/layer structure;
- bias, redundancy, essential variables and effective degree;
- synchronous versus asynchronous update semantics.

Do not match only topology, in-degree and bias: that leaves important local-rule
properties uncontrolled. Pin BoolForge version, source commit, RNG seed, and
exact generation mode for every ensemble.

### Published regulatory models

Use the 12 benchmark models in Hotstegs, Llano & Kestler, *Scientific Data* (2026),
DOI: 10.1038/s41597-026-07585-6, after downloading and digest-verifying the
original files. Until then, synthetic fixtures must be labelled synthetic and
must not be described as reproduced biological models.

### Inference methods

Compare against methods appropriate to each input regime, including BoolFunc-EA,
BoNesis, AEON, Bonesis and the methods in the 2026 Boolean-network-inference
review. Preserve each method's information assumptions; do not compare a
prior-informed method with a data-only method without reporting the difference.

### Dynamics and control

Compare small cases against exact state-space enumeration. For larger networks,
use established trap-space / succession-diagram / asynchronous-attractor tools
such as biobalm or SD-Markov-chain implementations. The exact small-network
census here is a correctness oracle, not a claim to replace those methods.

## Proposed benchmark protocol

1. **Semantics parity:** validate rule truth-table indexing, node labels, input
   ordering and update semantics against independently implemented fixtures.
2. **Published-model parity:** reproduce each published model's reported
   synchronous attractor statistics exactly before scoring new hypotheses.
3. **Matched null ensembles:** use BoolForge to create function-uniform ensembles
   under factorially controlled topology and rule properties.
4. **Dynamics-to-task tests:** use frozen input sequences and held-out seeds for
   temporal prediction, memory, sequence classification and simple strategic
   games. No training/test sequence overlap.
5. **Causal perturbation tests:** compare predicted changes after node clamps,
   edge/rule perturbations and input interventions against the simulator oracle,
   then separately against physical data when available.
6. **Model uncertainty:** retain all models compatible with the data and score
   robust decisions over the entire compatible set.
7. **Independent replication:** freeze source, data, seeds, metrics and analysis
   before external validation.

## Metrics

- exact semantic parity and attractor/basin agreement;
- structural precision/recall only when a justified ground-truth graph exists;
- dynamic prediction accuracy on held-out trajectories;
- attractor and basin calibration;
- prediction calibration (Brier/log loss) and decision regret;
- worst-case and expected intervention cost across plausible models;
- scheduler robustness, active intervention pulses and settling latency;
- robustness under noise, missing observations and batch shifts;
- task score per node, edge, update and memory byte;
- code runtime and peak memory on pinned hardware.

No aggregate score should hide poor performance on a dimension. A Pareto report is
preferred; a weighted score is permitted only with preregistered weights and
sensitivity analysis.

## Promotion targets (proposed, not achieved)

- 100% exact parity on the small semantics fixture suite.
- 12/12 exact published-model parity before any claim based on the published set.
- At least 3 independent BoolForge seeds per function/topology cell for initial
  exploration, then power-based replication for confirmatory comparisons.
- At least 30 independent seeds for final held-out computational-task comparisons.
- 90% interval coverage within a preregistered tolerance on synthetic ground truth.
- Zero silent substitution of synthetic models for biological models.
- Any claimed improvement over an external method must use pinned versions,
  equal information, equal tuning budgets and identical held-out test sets.

## Relationship to graph development

Symthaea issue #14173 concerns developmental graph growth for computational
reservoirs. That is related but distinct: growing graph topology is not the same
as inferring or updating biological regulatory rules. Keep developmental graph
construction, within-network adaptation and damage repair as separate benchmark
tracks.

## Evidence boundary

Passing software tests establishes only the semantics of this software kernel on
its tested fixtures. It does not establish that a particular biological network
uses a Boolean mechanism, that a simulated rule corresponds to a gene, that a
network learns, or that any phenotype intervention works in a living system.
