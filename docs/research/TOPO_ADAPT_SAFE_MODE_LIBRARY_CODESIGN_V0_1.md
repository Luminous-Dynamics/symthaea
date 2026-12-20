# TOPO-ADAPT Safe Mode Library Co-Design v0.1

**Status:** bounded exact optimizer for a finite robust action relation. Not a general contract synthesizer or production controller.

## Motivation

The minimum safe rectangle cover solves one question: how few rectangular local-action envelopes are needed to represent every robustly safe constant joint action?

It does not answer whether those modes can be safely deployed between one another. A minimum cover may contain disconnected components in its coordinate-wise bridge graph. Such a cover represents all safe actions but does not provide a direct safe migration path between every pair of selected modes.

This work makes deployability part of library synthesis.

## Formal object

Let the robustly safe constant joint-action relation be:

\[
R_{\mathrm{safe}} \subseteq A_1 \times \cdots \times A_n.
\]

A mode is a non-empty rectangle:

\[
M_j = M_{j,1} \times \cdots \times M_{j,n}
\]

such that \(M_j \subseteq R_{\mathrm{safe}}\).

A library \(L = \{M_1,\ldots,M_k\}\) is a complete cover when:

\[
R_{\mathrm{safe}} = \bigcup_{j=1}^k M_j.
\]

Two modes share a direct bridge when every coordinate intersection is non-empty:

\[
\forall i,\quad M_{a,i} \cap M_{b,i} \ne \emptyset.
\]

Their bridge is the coordinate-wise intersection rectangle. Since that bridge is a subset of both safe endpoint rectangles, its entire Cartesian product is robustly safe. The existing lattice verifier checks every partial narrowing/expansion state against the full outcome relation.

## Co-design objective

This reference uses a deterministic lexicographic objective:

1. Minimize safe cover cardinality.
2. Require a connected bridge graph for a fully interoperable selected library.
3. Minimize total projection installs over all directed mode-pair migrations.
4. Minimize bridge-graph diameter.
5. Minimize undirected edge count.
6. Break remaining ties by stable cover digest.

A disconnected minimum cover is retained in the analysis and counted, but is not selected as an all-pairs interoperable library. If there is no connected minimum cover, the current v0.1 selector returns no selected library rather than silently adding connectors or relaxing the minimum-cover condition. A future version can explicitly optimize connector-mode augmentation as a second tier.

The exact minimum-cover solver now accepts both rectangle-candidate and optimal-cover enumeration caps. Exceeding either cap returns an UNKNOWN result without reporting an incomplete search as complete.

## Actual KCRV fixture result

The committed model contains 8 worlds and 64 world/action rows. Independent enumeration over the actual public fixture gives:

- 7 robustly safe constant joint-action vectors;
- 19 robustly safe rectangles among 27 candidate rectangles;
- minimum cover size 3;
- 25 optimal three-mode covers;
- 7 of those covers are bridge-connected; 18 are disconnected.

The 25 minimum covers have the following graph structure:

| Measure | Distribution |
|---|---|
| Connected components per cover | 1: 7 covers; 2: 12 covers; 3: 6 covers |
| Undirected bridge edges | 0: 6 covers; 1: 12 covers; 2: 6 covers; 3: 1 cover |
| Diameter among connected covers | 1: 1 cover; 2: 6 covers |

The unique best connected cover under the stated objective is the three single-anchor library:

| Mode | Agent A | Agent B | Agent C |
|---|---|---|---|
| Anchor A | hold | hold / repair | hold / repair |
| Anchor B | hold / repair | hold | hold / repair |
| Anchor C | hold / repair | hold / repair | hold |

This library covers all seven safe joint-action vectors. Its bridge graph is a complete triangle:

- 3 undirected bridge edges;
- 6 directed source/target routes;
- every route is a single edge;
- 12 projection updates across the six directed routes;
- no handoff requires more than 2 projection updates;
- every narrowing and expansion intermediate is checked safe by the existing oracle.

This is a stronger operational result than a minimum cover chosen solely by cardinality. A minimum cover is not automatically a deployable library.

## Paradigm implications

### Safety and deployability should be co-designed

The current sequence "synthesize a cover, then try to deploy it" can produce disconnected libraries. The cover itself should be selected with a reconfiguration graph and handoff costs in the objective.

### Add connector modes deliberately

A disconnected minimum cover may be made deployable by adding a small number of safe connector modes. That creates a new optimization problem:

\[
\min \bigl(\text{cover size},\ \text{connector count},\ \text{migration cost}\bigr)
\]

subject to full safe-vector coverage and a connected safe bridge graph. Connector augmentation is not yet implemented here; it must be a separate explicit result, not a hidden addition to the reported minimum cover.

### Move from static action rectangles to contract libraries

Action rectangles cannot express temporal promises such as "B yields until A clears." Contract-based compositional shielding is a direct next step: lattice vertices should eventually be tuples of certified local temporal obligations, not just sets of instantaneous actions. The bridge condition then becomes a compatibility / assume-guarantee proof between contracts.

### Optimize more than install count

A production library should eventually optimize a Pareto frontier of mode count, projection installs, ACK traffic, recovery cost, worst-case service progress while narrowed, safety margin, and utility loss. The current objective is deliberately finite and reproducible.

## Related work and SOTA boundary

| Work | Established result | Correct comparison |
|---|---|---|
| Yang & Yoshida, *Generating Local Shields for Decentralised Partially Observable Markov Decision Processes*, PLACES 2026 | Compiles global shield processes into local Mealy shields with local safe-action sets. | Shield synthesis and local action projection are not claimed as novel here. The contribution is the deployability-aware selection of a library of certified modes. |
| Adalat et al., *Contract-Based Compositional Shielding for Safe Multi-Agent Reinforcement Learning*, arXiv:2606.14130 | Composes local LTL-safe obligations into a global guarantee. | Contract-valued modes may recover useful coordination that static action rectangles cannot express; this should be the next library representation. |
| R3R, *Decentralized Multi-Agent Collision Avoidance with Infinite-Horizon Safety*, arXiv:2510.06436 | Demonstrates asynchronous nonlinear-agent collision avoidance with infinite-horizon safety and up to 128 simulated agents. | Stronger physical-control guarantee on a different task. Our result is finite library synthesis and reconfiguration, not a better collision-avoidance controller. |
| Wei et al., *Verifiably Safe Decentralized Control via Event-Triggered Topology Switching*, arXiv:2611.23415 | Uses local certificates for intermittent reconnection and topology switching. | Natural comparator for extending library selection with event-triggered connectivity and safety-margin costs. |

Primary references:

- Yang & Yoshida: https://doi.org/10.4204/EPTCS.444.1 and https://arxiv.org/abs/2604.06873
- Adalat et al.: https://arxiv.org/abs/2606.14130
- R3R: https://arxiv.org/abs/2510.06436
- Event-triggered topology switching: https://arxiv.org/abs/2611.23415

## Benchmark contract

| Dimension | Measurement | Target |
|---|---|---|
| Cover correctness | Union of selected mode rectangles equals full safe joint relation | 100% on exact enumerable fixtures |
| Mode safety | All Cartesian actions in every selected rectangle pass every world/outcome | 0 false-safe modes |
| Library connectivity | Connected components, edge count, diameter, unreachable ordered pairs | 1 component for selected all-pairs library |
| Migration cost | All-pairs directed projection installs; max installs per pair | Report exact distribution; compare against all 25 minimum covers |
| Partial-state safety | Every bridge edge's partial narrowing/expansion state | 0 unsafe partial states |
| Search completeness | Candidate and optimal-cover counts with caps | UNKNOWN on any cap exhaustion |
| Reproducibility | Model digest, cover digest, selected mode IDs, bridge receipts | 100% of reported selection runs |

Scaling gates: first 10 agents × 2 actions, then 6 agents × 3 actions. Report candidate rectangle count, safe rectangle count, number of optimal covers, graph components, exact search limits, and UNKNOWN status before introducing symbolic or approximate methods.

## Running

From the benchmark root:

    python reference/verify_safe_mode_library_codesign.py
    python -m unittest discover -s reference -p 'test_safe_mode_library_codesign.py' -v

The unit tests use a synthetic one-world model with the same safe joint-action relation. The verifier command binds to the actual pinned KCRV fixture and runs the full outcome-table checks.
