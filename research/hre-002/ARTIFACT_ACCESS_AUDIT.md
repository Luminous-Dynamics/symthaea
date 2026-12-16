# HRE-002 — artifact, data and rights audit

**Audit date:** 2026-12-16  
**Scope:** metadata and public documentation review only; no model checkpoint or controlled genomic dataset downloaded.

| Asset | Public source / version | Evidence status | Access / rights notes | HRE disposition |
|---|---|---|---|---|
| hEVO v2 | bioRxiv v2, 2026-12-08, DOI 10.64898/2026.10.19.760276 | Preprint; not peer reviewed | Paper CC-BY-NC-ND 4.0. Code, weights, training data and commercial-use rights not verified | Include in literature ledger; no reproduction or redistribution until artifacts and permissions are audited |
| pVEP | bioRxiv, 2026-04-07, DOI 10.64898/2026.04.04.715328 | Preprint; not peer reviewed | Paper CC-BY-4.0. Underlying model/checkpoint and source-data licences need separate audit | Reproduce method only where dependencies and input rights are explicit |
| AlphaGenome 1 | Nature, DOI 10.1038/s41586-025-10014-0; public research code | Peer-reviewed publication | API and Atlas outputs have non-commercial research conditions and restrictions on model-training reuse and clinical use; inspect current terms before every use | Matched research baseline only; output is not training data |
| AlphaGenome 2 | Google Cloud model documentation, checked 2026-12-16 | Preview product documentation | Access, deployment and terms are version-specific; do not assume v1 and v2 artifacts are interchangeable | Separate Preview profile; no performance claim absent matched evaluation |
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
