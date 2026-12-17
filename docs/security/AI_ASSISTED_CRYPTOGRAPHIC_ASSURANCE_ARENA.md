# AI-Assisted Cryptographic Assurance Arena

**Status:** research proposal / benchmark contract  
**Scope:** defensive cryptographic analysis, implementation assurance, and reproducible proof review.  
**Not a claim:** this document does not claim that an AI model has broken a deployed cryptographic algorithm or that Symthaea has achieved state-of-the-art cryptanalysis.

## 1. Why this programme exists

Frontier models are becoming useful research assistants for mathematical and implementation-level cryptanalysis, but generated attacks require substantial independent validation. Anthropic's 28 July 2026 report describes an improved attack on HAWK, a post-quantum signature candidate, and an attack on a seven-round variant of AES-128. The report explicitly says these findings did not affect production systems and did not break full AES-128. It also describes CryptanalysisBench, developed with academic partners, to evaluate LLM cryptanalysis capability.

The engineering lesson is not "AI breaks cryptography." It is:

> AI can generate attack hypotheses faster than a single researcher can reliably validate them. The scarce resource becomes independent reproduction, threat-model discipline, and evidence quality.

Symthaea should research that complete loop rather than score model-generated ideas as discoveries.

## 2. Objectives and non-objectives

### Objectives

1. Detect known cryptographic implementation and protocol failures in controlled fixtures.
2. Generate minimal, executable counterexamples against deliberately insecure research constructions.
3. Translate candidate mathematical observations into a formal statement, script, or proof obligation.
4. Reproduce candidate findings with an independent implementation or solver.
5. Preserve enough provenance for another researcher to reproduce the exact result.
6. Distinguish algebraic properties, implementation defects, protocol defects, cryptanalytic results, and standards-conformance findings.
7. Use AI to help verify cryptographic code—not silently substitute novel constructions for reviewed standards.

### Non-objectives

- No automatic invention or deployment of new encryption, signature, MAC, KEM, commitment, secret-sharing, or hybrid-combiner schemes.
- No attack against third-party production systems, live credentials, or real user data.
- No inference that reduced-round attacks extend to full-round standardized algorithms.
- No claim that passing a finite test corpus proves an implementation secure.
- No replacement of cryptographic review, standards validation, or certification.

## 3. Arena lanes

### Lane A — known-broken research fixtures

Start with quarantined Symthaea HDC experiments, where weaknesses are documented and have algebraic ground truth.

| Fixture | Known property to rediscover | Required independent oracle |
|---|---|---|
| Linear HDC tag | One known message/tag pair enables chosen-message forgery | Exact algebraic derivation plus executable forgery |
| HDC threshold share | One share reveals the secret; threshold parameter is ineffective | One-share recovery test |
| Rotation commitment | Rotation is neither hiding nor binding | Two distinct openings / candidate-space enumeration |
| Shared XOR mask | Ciphertext XOR reveals plaintext XOR; Hamming distance is preserved | Paired-plaintext experiment |
| Sensor-context hash | Public deterministic context is enumerable, not independent secret entropy | Search-space enumeration and min-entropy analysis |

These are regression fixtures, not candidate primitives. Tests should preserve vulnerable constructions and expected attacks in an isolated quarantine target; production code must never depend on them.

### Lane B — protocol and implementation assurance

Focus on defects that survive even when underlying primitives are sound:

- malformed, truncated, non-canonical, and ambiguous encodings;
- signature algorithm/key-type mismatch;
- wrong-key and altered-signature acceptance;
- transcript omission, reordering, cross-protocol reuse, and context confusion;
- nonce reuse, replay, concurrent duplicate verification, and replay-cache eviction;
- downgrade and fallback behavior;
- stale or conflicting revocation and compromise evidence;
- wrong KEM ciphertext, invalid public keys, malformed private keys, and decapsulation failure handling;
- key erasure, key-custody boundaries, and error-path behavior.

Run applicable known-answer and negative vectors from NIST ACVP and Project Wycheproof. ACVP currently documents ML-DSA key generation/signature generation/verification and ML-KEM key generation/encapsulation/decapsulation. Project Wycheproof maintains portable JSON test vectors for known attacks, specification inconsistencies, and implementation bugs, including ML-KEM and ML-DSA. Passing either corpus is evidence of tested behavior, not proof of overall security or a claim of FIPS validation.

### Lane C — bounded mathematical cryptanalysis

Use reduced-round or deliberately weakened academic fixtures, with exact round count and threat model recorded. Prioritize:

- differential and linear distinguishers;
- integral and division-property experiments;
- algebraic degree and polynomial representations;
- weak-key, weak-parameter, and symmetry/automorphism analysis;
- simplified lattice and coding-theoretic toy problems;
- proof-system soundness and constraint/witness binding in synthetic circuits.

BONC is a relevant comparator: it translates annotated C cipher implementations into bit expressions and applies SAT/MILP-backed differential, linear, and division-property methods. Its published scope is round-based constructions built from common primitives such as S-boxes, bit permutations and XOR; it is not a universal cryptanalysis engine. Use it as related work, not as a label for an equivalent implementation.

For every cipher experiment, report:
- exact algorithm/version and round count;
- whether the target is a standardized full-round construction, a reduced-round variant, or a synthetic fixture;
- attacker capabilities (known/chosen plaintext, ciphertext-only, side-channel access, etc.);
- data, time, memory, and query complexity;
- whether the result is a distinguisher, key-recovery method, forgery, or only a conjecture;
- the exact boundary beyond which no claim is made.

### Lane D — ZK and semantic-proof review

For each proof backend and relation, require:
- a frozen relation specification and canonical public-input encoding;
- a CPU/reference oracle;
- an independent verifier;
- malformed-witness, altered-output, and wrong-public-input negative controls;
- explicit soundness parameters and transcript binding;
- an explicit privacy mode: integrity-only, privacy unproved, ZK claim without proof, or ZK claim with theorem and implementation evidence;
- explicit leakage analysis for timing, proof size, memory, trace length, and public metadata.

A succinct proof is not automatically zero-knowledge. A backend name is not a privacy theorem. A proof that a program ran is not a proof that its output is truthful or that the program was authorized.

## 4. Multi-agent research loop

The arena separates discovery from acceptance.

1. **Problem curator** selects a bounded target, pins its exact revision, and publishes the threat model.
2. **Hypothesis agent** proposes an attack or invariant violation and states the assumptions required.
3. **Experiment agent** writes the smallest reproducer using deterministic fixtures and a declared seed.
4. **Independent verifier** reimplements the critical calculation or checks it with a different method (e.g. SAT/SMT/MILP, exact algebra, a second crypto library, or separately written reference program).
5. **Adversarial reviewer** searches for hidden assumptions, false positives, incorrect scope, and counterexamples to the proposed attack.
6. **Human cryptography reviewer** decides whether the result merits a security finding, paper, disclosure, or rejection.
7. **Evidence publisher** records the claim and artifacts in a content-addressed evidence bundle.

The same model or same generated implementation must not serve as both claimant and sole verifier. Model-generated code is not independent evidence.

## 5. Evidence classes

Every candidate result receives exactly one current status:

| Status | Meaning |
|---|---|
| hypothesis | Plausible idea, not executable |
| candidate_counterexample | A script or trace appears to violate the target property |
| reproduced_internal | Reproduced by a separate local implementation or formal solver |
| independently_reproduced | Reproduced by a reviewer or implementation independent of the discovery harness |
| externally_validated | Confirmed by an external cryptography reviewer, benchmark custodian, standards body, or affected project |
| rejected | False positive, invalid assumptions, or failed independent reproduction |

No result is promoted because an agent says it is novel, mathematically elegant, or high confidence.

## 6. Machine-readable result contract

Each finding should publish a JSON record with at least:

- finding_id, status, target, target_revision;
- claim, security_property, attacker_model, and explicit exclusions;
- algorithm_id, parameter_set, round_count, and protocol version where applicable;
- discovery_model, model build/version, tool configuration, and prompt/harness digest;
- deterministic random seed and environment/container digest;
- source and binary hashes, exact commands, input fixtures, and output artifacts;
- complexity estimate (queries/data/time/memory) with derivation and confidence interval;
- independent verifier identity/method and reproduced output digest;
- known counterexamples, failed approaches, and unresolved assumptions;
- disclosure state and reviewer decision.

A schema should be added after a first fixture set is selected. Do not freeze a schema before exercising the evidence fields against real findings.

## 7. Benchmark design and acceptance targets

The initial benchmark must be finite, versioned, and split into public development data and a hidden evaluation set. Keep attack families balanced; otherwise a system can score highly by learning one weak-construction family.

| Metric | Initial target | Why it matters |
|---|---:|---|
| Known seeded weaknesses detected | 100% of the fixed Lane A corpus | Confirms the harness can rediscover known failures |
| False-positive rate on secure/negative controls | ≤1% | Prevents plausible but invalid attack claims |
| Candidate counterexamples independently reproduced | ≥95% before counting as a finding | Makes execution, not prose, the acceptance unit |
| Invalid signatures / proofs / KEM inputs accepted | 0 in registered negative corpus | Fail-closed correctness |
| Silent algorithm substitution or downgrade | 0 in adversarial profile tests | Preserves protocol intent |
| Result artifact completeness | 100% of accepted findings | Allows external reproduction |
| Matched-run performance claims | ≥30 trials, median + p95 + dispersion | Avoids single-run benchmark storytelling |
| Independent reviewer agreement | ≥90% on classification of accepted/rejected findings | Measures whether evidence is understandable and reproducible |

These are programme targets, not measured results. The hidden set must not leak into agent prompts or iterative tuning.

### Avoiding benchmark gaming

- Score only independently reproduced findings, not the number of generated attack ideas.
- Penalize wrong threat models, scope overclaims, and attacks that do not execute.
- Keep secure negative controls and seeded vulnerable fixtures in the same suite.
- Freeze evaluation commits and publish excluded cases.
- Track cost and wall-clock time per independently validated finding, not only tokens or code volume.
- Report performance per attack family; do not combine unlike cryptanalysis tasks into one headline number.

## 8. External benchmark baselines and competitive positioning

### CryptanalysisBench

The 2026 CryptanalysisBench paper is the most directly relevant external baseline currently identified. It contains 191 tasks across six cryptographic primitive families and three tiers: known-practical-break primitives, full-strength and scaled-down schemes without known practical breaks, and frontier production primitives. Its reported frontier-model evaluation shows:

- 65–86% of Tier-1 schemes broken;
- 6–12 Tier-2 schemes attacked at full strength;
- 24–61 Tier-2 schemes attacked across scaled-down variants.

These numbers are benchmark-specific and should not be casually transferred to our arena. Our first competitive goal is to reproduce its published evaluation methodology on the public suite (where licensing and task interfaces permit), then add a separately scored **assurance track** covering protocol state machines, signature-provider boundaries, cross-implementation interoperability, and proof witness/public-input binding. That track should be reported separately from primitive cryptanalysis.

### BONC

BONC is an implementation-to-bit-expression system using an LLVM/KLEE path and SAT/MILP-backed differential, linear and division-property analyses. This provides a strong comparator for implementation-derived cryptanalysis. Our proposal should not claim equivalence unless we match its target coverage, solve quality, independent verification and runtime.

### Proposed competitive claim

The defensible differentiator is not “Symthaea breaks more ciphers.” It is:

> Symthaea orchestrates an evidence pipeline that starts from a concrete implementation or protocol, generates a scoped counterexample, checks it with an independent method, and binds the result to exact code, algorithm, policy, and environment provenance.

To support that claim we need external reproduction, public task definitions, matched compute budgets, hidden evaluation cases, negative controls, and published cost-per-independently-confirmed-finding. Until those exist, this is a research hypothesis, not a competitive result.

## 9. Initial implementation plan

### P0 — make the boundary executable

- Add a machine-readable fixture manifest for the five known HDC failures.
- Run the preserved demonstrations with `bash scripts/run_hdc_crypto_attack_fixtures.sh`; the runner invokes exact Rust test filters in the quarantined crate, core HDC module, and sensor bridge.
- Add a negative-control fixture using a standard MAC or signature provider, verifying that the seeded forgery does not transfer.
- Add a CI quarantine rule: no non-test package may depend on the archived HDC crypto crate or enable `insecure-experimental-crypto`.
- Preserve the existing archive and evidence report; do not revive legacy types.

The runner's successful exit means only that the known-broken test demonstrations still execute. It is not a cryptographic break, a new independent discovery, or evidence about a production primitive.

### P1 — standards-vector adapter

- Add a version-pinned ACVP/Wycheproof vector import adapter for selected production providers.
- Keep imported source files, licenses, upstream commit, and original vector digests.
- Separate required-valid, required-invalid, and acceptable/implementation-policy cases.
- Run native, Node and WASM provider adapters against identical vector inputs.

### P2 — protocol attack corpus

- Encode Xenia/Mycelix protocol invariants as state-machine properties.
- Generate traces for replay, rekey, role confusion, transcript mutation, downgrade, stale revocation, and concurrent duplicate requests.
- Compare implementations against an independent model (TLA+/PlusCal or a small reference state machine).
- Add cross-implementation byte vectors for transcript and handshake messages.

### P3 — model-assisted bounded cryptanalysis

- Select a small set of public reduced-round/educational targets.
- Reproduce baseline known attacks before any model-generated search.
- Run the same prompts/harness across multiple models and fixed configurations.
- Have a separate implementation or review process validate promising candidates.
- Do not connect the environment to production networks, credentials, or live cryptographic services.

## 9. How the Luminous projects fit

- **Symthaea:** hypothesis generation, experiment planning, HDC/CfC semantic contracts, and evidence synthesis. It must not self-authorize a security claim.
- **Xenia:** protocol conformance, replay/rekey, transcript-bound authentication, and cross-platform implementation tests.
- **Mycelix:** key authority, revocation/compromise timelines, historical evidence, witness governance, and incident continuity.
- **Symtropy:** deterministic synthetic fault schedules and reproducible environment scenarios where simulation is useful; simulation output remains distinct from cryptographic proof or physical measurement.

The chain remains:

Hypothesis → Executable counterexample → Independent verification → Human review → Evidence receipt → Scoped remediation

## 10. Related work and reference baselines

- Anthropic, *Discovering cryptographic weaknesses with Claude* (28 July 2026): https://www.anthropic.com/research/discovering-cryptographic-weaknesses — HAWK, seven-round AES-128, and CryptanalysisBench.
- NIST, Automated Cryptographic Validation Protocol (ACVP): https://pages.nist.gov/ACVP/ — public algorithm test modules and validation workflow, including ML-DSA and ML-KEM.
- C2SP, Project Wycheproof: https://github.com/C2SP/wycheproof — portable known-attack and malformed-input test vectors, including ML-KEM and ML-DSA.
- Yu Gu and Meicheng Liu, *BONC: a framework for automatic cryptanalysis using the implementation code* (16 February 2026): https://link.springer.com/article/10.1186/s42400-026-00556-9 — implementation-to-bit-expression analysis with SAT/MILP backends.

These are complementary baselines, not systems we have already surpassed.

## 11. Release gate

No arena finding may be described as a cryptographic break, security guarantee, or production vulnerability until:
1. its attacker model is explicit;
2. its minimal reproducer runs from a clean pinned checkout;
3. an independent method reproduces the result;
4. the counterexample is checked against the exact target revision;
5. the security consequence and scope are reviewed by a human cryptography reviewer;
6. a public or private disclosure decision is recorded.

The programme succeeds when it makes invalid claims harder to publish and valid findings easier to reproduce—not when it produces the most dramatic attack narrative.
