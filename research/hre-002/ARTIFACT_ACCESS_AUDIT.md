# HRE-002 — artifact, data and rights audit

**Audit date:** 2026-12-16  
**Scope:** metadata and public documentation review only; no model checkpoint or controlled genomic dataset downloaded.

| Asset | Public source / version | Evidence status | Access / rights notes | HRE disposition |
|---|---|---|---|---|
| hEVO v2 | bioRxiv v2, 2026-12-08, DOI 10.64898/2026.10.19.760276 | Preprint; not peer reviewed | Paper CC-BY-NC-ND 4.0. Code, weights, training data and commercial-use rights not verified | Include in literature ledger; no reproduction or redistribution until artifacts and permissions are audited |
| pVEP | bioRxiv, 2026-04-07, DOI 10.64898/2026.04.04.715328 | Preprint; not peer reviewed | Paper CC-BY-4.0. Underlying model/checkpoint and source-data licences need separate audit | Reproduce method only where dependencies and input rights are explicit |
| AlphaGenome 1 | Nature, DOI 10.1038/s41586-025-10014-0; public research code | Peer-reviewed publication | API and Atlas outputs have non-commercial research conditions and restrictions on model-training reuse and clinical use; inspect current terms before every use | Matched research baseline only; output is not training data |
| AlphaGenome 2 | bioRxiv preprint DOI 10.64898/2026.11.11.765857 (posted 2026-11-17); official DeepMind announcement 2026-11-11 | Preprint, not peer reviewed; official announcement of non-commercial research API | DeepMind says non-commercial research API available and commercial research in private preview; verify live API/output terms. Research use only; not clinical/diagnostic. | Separate AG2 profile; author-reported TenK10K 30% vs 16% causal recall at 90% precision and 43% vs 23% directional recall at 90% accuracy; independent HRE reproduction pending. |
| SAIGE-QTL | Nature Genetics, DOI 10.1038/s41588-026-02798-2 | Peer-reviewed method | Source repository declares a GPL family licence; pin commit and respect copyleft if incorporating code | External executable baseline; prefer subprocess/container interface pending licensing review |
| jaxQTL | Nature Genetics, DOI 10.1038/s41588-026-02830-5 | Peer-reviewed method | Repository reports MIT; verify exact tag/commit and dependency licences | External executable baseline |
| CASTIE | medRxiv DOI 10.64898/2026.08.13.26360300; used in TenK10K Nature paper | Preprint method; downstream use in peer-reviewed Nature study | The TenK10K data card documents a 2026-11-16 update to state-interaction results | Pin exact CASTIE version and corrected result assets |
| HPRC Release 2 | Official HPRC release timeline, Spring 2025 | Public consortium release | Check sample-specific consent and resource terms | Candidate phased assembly reference |
| HPRC Release 3 | Official timeline currently describes Summer 2026 as planned release | Actual release artifact not verified in this audit | Do not infer release completion from target date | Blocked until immutable release page and files are confirmed |
| TenK10K public summaries | Hugging Face dataset card, checked 2026-12-16 | Public summary outputs | Card records allele-flip correction on 2026-06-27 and CASTIE update on 2026-11-16; individual-level data remain controlled | Public summary data only; require asset hash and schema validation |

## Source references

- hEVO: https://doi.org/10.64898/2026.10.19.760276
- pVEP: https://doi.org/10.64898/2026.04.04.715328
- AlphaGenome paper: https://doi.org/10.1038/s41586-025-10014-0
- AlphaGenome 2/1 model documentation: https://docs.cloud.google.com/gemini/platform/models/alphagenome/alphagenome
- AlphaGenome terms/FAQ: https://google-deepmind-alphagenome.readthedocs-hosted.com/faqs.html
- SAIGE-QTL: https://doi.org/10.1038/s41588-026-02798-2
- jaxQTL: https://doi.org/10.1038/s41588-026-02830-5
- CASTIE: https://doi.org/10.64898/2026.08.13.26360300
- TenK10K data card: https://huggingface.co/datasets/anglixue/TenK10K_multiome
- HPRC release timeline: https://humanpangenome.org/release-timeline/

## Hard access rules

- No controlled individual-level data are committed to GitHub.
- Dataset cards, licences and consent are evaluated at the asset level, not inherited from the paper.
- A public code repository does not imply public model weights or training data.
- A model API response is not automatically reusable as training material.
- If data cannot be obtained under clear terms, the associated empirical benchmark remains pending; synthetic tests do not substitute for it.


## AlphaGenome 2 evaluation note (2026-12-16)

The 2026-11-17 bioRxiv preprint and 2026-11-11 official announcement describe AlphaGenome 2 as a condition-aware model receiving a 1-Mb DNA sequence plus a tissue/cell-type/cell-state condition. The authors report training on more than 107 million individual cell profiles across 68 tissues, expression-derived conditioning for unseen single-cell datasets/states, and cross-modality imputation. On their TenK10K evaluation they report causal sc-eQTL recall 30% vs 16% and directional gene-effect recall 43% vs 23% at the stated fixed precision/accuracy points. These figures are author-reported preprint results and cannot be treated as independently reproduced HRE performance.

Sources:
- Preprint: https://doi.org/10.64898/2026.11.11.765857
- Official announcement: https://deepmind.google/blog/alphagenome-2-deciphering-how-cells-read-dna-to-better-understand-disease/

The new STATE-003 task requires a model-training overlap audit and donor/study/state/assay-held-out testing. A benchmark called "unseen state" is not valid if the same donor, state labels, ATAC targets, or derived condition encoder targets leaked into training.
