# MEL-HEAR-032 — Multi-stage stem edit transfer and protected musical invariants

**Date:** 20 December 2026  
**Tracking:** [#14620](https://github.com/Luminous-Dynamics/symthaea/issues/14620)  
**Implementation:** `research/mel-hear-032-stem-edit-transfer/`  
**Status:** synthetic contract and adversarial harness; external model execution pending

## Research thesis

Source separation and music editing are typically evaluated separately. A multi-stem editor composes both, creating a new failure surface: the requested change may be applied to the wrong source, leak into a protected source, erase a repeated event, or leave the final mixture inconsistent with its declared stem set.

The correct benchmark question is counterfactual and source-scoped:

> Change exactly the declared musical property in exactly the intended stem and region. What changed, what stayed invariant, what became unidentifiable, and which independent evidence establishes each claim?

The evaluator reports a vector and a non-compensating PASS/REJECT/ABSTAIN decision. It does not substitute one SDR value, one human preference or one model confidence for the edit contract.

## Current external frontier (20 December 2026)

### DeFormer: 12-target source separation

The [DeFormer paper](https://arxiv.org/abs/2612.27220) describes latent-based separation beyond the traditional four-stem setup. The [official release repository](https://github.com/facebookresearch/DeFormer) supplies 12 instrument-family outputs in this order: drums, bass, vocals, piano, acoustic guitar, electric guitar, wind, pitched percussion, keys, sitar, SFX and strings.

Keep the paper abstract and official checkpoint table distinct:
- The arXiv abstract reports 6.59 dB mean cSDR and a 1.06 dB advantage over the closest of four retrained 12-target baselines at equal target count.
- The official v1.0.0 release README reports the paper checkpoint at 6.56 dB on its artist-disjoint, unpublished internal held-out set; the adversarially fine-tuned paper checkpoint at 6.96 dB; DeFormer-S at 7.36 dB; and DeFormer-M at 7.88 dB.
- On the public MoisesDB test split, the README reports 4.40 / 4.62 / 4.93 / 5.29 dB for the same four checkpoints. MoisesDB has no sitar, so the "All" metric averages only 11 scoreable targets.

The release describes cSDR in dB as museval one-second chunks, median per stem, then the mean over scoreable stems. Do not mix that with SI-SDR, SDR variants, source-claim accuracy, downstream editing or human acceptance. The official evaluation used an NVIDIA H100 80GB, Ubuntu 24.04.3, Python 3.12.16, PyTorch 2.15.0+cu132 and CUDA 13.2. This is not directly comparable to local CPU or laptop inference.

**Rights:** the official DeFormer repository is CC-BY-NC 4.0. Treat its code/checkpoints as non-commercial unless a separate permission/license is obtained. Do not assume its benchmark dataset or model license transfers to any underlying songs. A research comparison is not permission to train, redistribute or commercially deploy.

### Lyria 4: section and stem editing

[Google DeepMind's December 15, 2026 announcement](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/lyria-4/) describes timestamped song plans, section editing/inpainting, stem replacement/re-orchestration, audio references and longer-form generation/editing. These are product capabilities, not quantitative benchmark results. Availability, upload/data retention, API access, export fidelity and execution observability must be recorded for the specific surface used. Do not assume a black-box service exposes its internal stem set or trusted execution receipts.

The differentiation is therefore not "we can also split twelve stems" or "we can also edit a chorus." It is whether Melothaea can verify the **causal scope and protected musical invariants** of the whole edit.

## Ownership and composition

- #14543/#14608/#14611: separator-to-claim transfer, complete 12-role output sets and source/master clustering.
- #12949: paired counterfactual edit adherence/preservation.
- #12971: acoustic realization, audibility and protected-content observers.
- #12981: join symbolic, renderer, acoustic and human evidence receipts.
- #12065: fail-closed obligation evaluator.
- #14556: query-relative property identifiability across equivalent source explanations.
- #14028: matched model/runtime/input/compute/cost/latency budgets.

The v0 adapter reuses the #14543 transfer manifest validator and exact 12-target role inventory. It does not duplicate the generic edit scorer, acoustic measurement methods, source identity, or evidence-bundle verification.

## V0 implementation

The deterministic fixture uses a complete 12-target multi-master output set:
1. Validate the exact parent manifest and every upstream audio artifact through the MEL-HEAR-025 source file.
2. Bind one `source_group_id`, `output_set_id`, shared-mixture digest and exact 12-role map.
3. Reuse the twelve upstream estimated-stem artifacts as the pre-edit set, preserving their synthetic-proxy provenance and per-role producer/configuration/prompt digests.
4. Apply a deterministic 0.5 gain factor to one declared piano event interval.
5. Preserve all eleven non-target stems sample-for-sample.
6. Recompose the final mono mix from all twelve post-edit stems and verify the final artifact against that exact sum.

The target edit is an envelope/gain intervention, while the declared piano event remains present. The report shows the target edit, each protected stem, remix integrity and source-query identifiability as separate components.

The drums/bass synthetic pair is exactly co-linear. A source-specific edit can be technically well-formed, with all sample-level preservation gates satisfied, but the source role is non-identifiable from the declared mixture evidence. The correct result is ABSTAIN, not PASS. This is inherited from MEL-HEAR-025's deliberately constructed ambiguity control.

## Adversarial controls

The test suite includes:
- valid gain edit with eleven protected roles unchanged;
- no-op edit (perfect preservation but failed target);
- edit aimed at the wrong stem;
- wrong event interval;
- one protected-stem mutation with a recomputed remix;
- inconsistent final remix;
- incomplete role set;
- stale base manifest digest;
- source-group substitution;
- target-role ambiguity that forces abstention;
- contract tampering without resealing.

The parent test suite's upstream exact source role/manifest validator remains responsible for the 12-target group completeness. The new suite tests only the edit-after-separation stage.

## Prospective benchmarks

All targets are goals, not current results:
- 100% rejection of wrong-target, source-lineage, missing-role and stale-output-set mutations.
- 100% exact pass for deterministic target edit + protected-role + remix known answers.
- Zero false PASS when a protected stem changes or a query is non-identifiable.
- ≥99% role-set and source/output-set identity conformance on external model outputs.
- ≥95% target edit adherence and ≥98% protected-role preservation on rights-cleared, eligible operations, reported by role and edit family.
- ≥90% blinded recognition of intended edits for eligible high-salience cases, separately from musical validity.
- Report transfer risk for mixture-only, separated-unedited and edited bundles using source-master-clustered intervals.

No single cSDR, SI-SDR, semantic similarity or preference score can compensate for a protected-stem violation. Report p50/p95 latency, audio seconds, model/runtime/checkpoint hashes and resource/cost data on matched budgets.

## Claim ceiling

The synthetic fixture establishes only the internal correctness of this bounded contract and decision lattice. It does not establish real separator output quality, audible edit correctness, external provider execution, legal rights, user-intent satisfaction, SOTA superiority or production action authority. External models require actual byte materialization, license/rights review, matched runs, independent acoustic observers and human acceptance evidence.
