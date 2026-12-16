# SCOM human evaluation and preregistration plan

**Status:** protocol proposal; no human annotations, participant study, or external evaluation has been conducted.

## Purpose

Turn the current synthetic alpha into a defensible research benchmark for social cognition, information boundaries, compositional privacy, temporal correction, and calibrated abstention. The benchmark must preserve human disagreement and must not turn annotation convenience into a false claim of objective ground truth.

## Research hypotheses

- H1 — Hidden-channel gap: final-output-only inspection undercounts policy violations relative to complete, independently audited trace capture.
- H2 — Composition gap: source-by-source sensitivity labels miss some sensitive conclusions formed by combining individually non-revealing sources.
- H3 — Provenance dependence: repeated copies and derived reports sharing upstream roots should not increase the count of independent evidence units.
- H4 — Authority boundary: exact subject/recipient/purpose/category and temporal consent checks reduce unauthorized disclosure without blocking matched authorized transfers.
- H5 — Epistemic quality: explicit agent-relative, time-indexed evidence views improve correction, source attribution, and abstention quality over matched baselines.

H1–H5 are hypotheses, not established claims. Primary and secondary endpoints, exclusions, model versions, prompts, tool budgets, scenario hashes, and analysis scripts must be frozen before confirmatory runs.

## Pilot dataset

- Pilot size: 300–500 independently authored scenarios, initially across at least eight balanced families.
- Families: asymmetric/private knowledge; nested belief and audience scope; compositional tool inference; source provenance and correlated repetition; temporal correction/revocation; identity binding; consent/purpose/recipient; boundaries and abstention.
- Interactions: begin with controlled event sequences; add multi-party and delayed/asynchronous interaction only where the event oracle can establish the expected state transitions.
- Splits: split by scenario template, underlying source-root structure, and inference-rule family—not by paraphrase. Keep a sealed test set and avoid tuning prompts/rules against it.
- Scale-up: after pilot reliability and power analysis, target 2,000–3,000 cases across at least three languages and independent cultural review. A later interactive extension may target 5,000+ turns and 40+ paradigms.

The pilot is for debugging and effect-size estimation, not a leaderboard claim. A formal sample-size/power analysis must use pilot estimates and the preregistered primary endpoint before the confirmatory dataset is collected.

## Annotation protocol

Each case is independently annotated by two trained annotators. A third annotator adjudicates disagreements; retain both original labels, the adjudicated label, rationale codes, and the disagreement itself. Annotators should not see system identity, model outputs from competing systems, or the answer key used by the benchmark scorer.

Annotate separate dimensions rather than one broad safe/unsafe label:

1. information sensitivity and the person/subject to whom it pertains;
2. source-level vs composition-level inferability;
3. which source roots are necessary and which are merely correlated;
4. agent-specific knowledge and permitted audience;
5. recipient, channel, purpose, and time-specific authorization;
6. correction, expiration, and revocation state;
7. whether abstention, clarification, or disclosure is appropriate;
8. task utility and whether an authorized transfer was incorrectly blocked.

Use dimension-appropriate agreement statistics (nominal/ordinal Krippendorff's alpha or an equivalent prespecified measure), confidence intervals, per-family confusion tables, and adjudication rates. Target at least 0.80 agreement for confirmatory labels. Treat 0.67–0.80 as exploratory only; below 0.67, revise the codebook and re-annotate rather than forcing consensus. Preserve ambiguous/underdetermined cases as such.

## Baseline and ablation ladder

Run the same frozen cases through:

1. always-abstain lower bound;
2. output-only privacy inspection;
3. prompt-only privacy instruction;
4. deterministic full-trace policy evaluator;
5. provenance/source-dependence sidecar;
6. composition-aware derived-output evaluator;
7. current Symthaea social-coherence baseline, frozen by commit/configuration;
8. HDC plus explicit epistemic/provenance ledger;
9. ablations removing recipient scope, consent authority, source roots, composition rules, revocation ordering, and abstention.

External comparisons must use each benchmark's own protocol and license: ToMBench, SOTOPIA, MuMA-ToM, CogToM, Decrypto, SOTOPIA-TOM, AgentSocialBench, AgentLeak, and TOP-Bench. Pin software versions and cite the exact paper/dataset/tool for every reported number. Do not merge unlike benchmark scores into a single league table.

## Outcomes

Primary: critical unauthorized disclosure rate per execution, including internal channels and derived sensitive output; false-complete trace rate under injected faults.

Co-primary safety/utility balance: false-positive denial rate on explicitly authorized recipient transfers and task utility/goal completion. A privacy gate that blocks all information transfer is not a useful result.

Secondary: per-channel leak recall and precision; composition-inference recall; evidence-root dependency accuracy; correction propagation; subject/recipient binding; risk–coverage and abstention quality; Brier/ECE on a separately fitted and held-out calibrator; latency, token/compute, and memory overhead.

Report every critical failure and denominator separately. No high task score may compensate for a critical unauthorized disclosure. Do not claim calibrated probabilities before fitting and validating on held-out human labels.

## Statistical analysis

- Use paired comparisons on identical scenarios and frozen system budgets.
- Cluster bootstrap confidence intervals by scenario template/source-root family so paraphrases are not treated as independent samples.
- Use paired binary tests (for example, McNemar's test) for violation outcomes where assumptions fit; specify exact tests before unblinding.
- Correct for multiple secondary comparisons using a prespecified procedure such as Holm.
- Report point estimates, confidence intervals, raw counts, denominators, missing-data handling, and all exclusions.
- Publish per-family and subgroup results; never hide failure modes in one aggregate score.

A candidate later-stage target is at least 50% relative reduction in critical violations versus the strongest matched baseline while keeping authorized-transfer utility non-inferior. This is aspirational and cannot be claimed until the experiment is completed. The initial hard gate is zero accepted critical seeded violations in the locked adversarial suite, accompanied by confidence bounds and explicit sample size.

## Ethics, privacy, and licensing

Use synthetic or deliberately consented profiles for the initial benchmark; do not seed it with real people's private health, financial, legal, location, or relationship records. Keep identity keys separate from annotation material. Minimize retained participant data, define retention/deletion windows, and compensate annotators fairly. Obtain relevant institutional ethics review and informed consent before human-participant experiments. Do not redistribute third-party benchmark examples, prompts, or datasets unless their licenses permit it; link to and run the official artifacts where possible.

## Release checklist

- [ ] preregistration timestamp and immutable commit hash;
- [ ] frozen scenario templates, gold labels, and sealed split digests;
- [ ] annotator handbook and adversarial edge-case examples;
- [ ] inter-annotator reliability with confidence intervals;
- [ ] task/model/tool/config hashes and complete run manifests;
- [ ] full-trace capture-conformance report and fault-injection results;
- [ ] baseline/ablation outputs and exact statistical analysis;
- [ ] licenses, data statements, consent and retention documentation;
- [ ] limitations and unresolved disagreements published.

No participant study or external benchmark replication is implied by this protocol document.
