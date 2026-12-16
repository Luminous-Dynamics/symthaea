# STATE-003 — Expression-conditioned transfer to unseen cell states

**Status:** benchmark protocol; no AlphaGenome 2 or biological result reproduced  
**Parent:** HRE-002 #14458

## Motivation

AlphaGenome 2 (AG2) is a major current baseline. Its 2026-11-17 bioRxiv preprint describes a condition-aware 1-Mb sequence-to-function model that takes a tissue/cell-type/cell-state condition and can infer condition embeddings from expression data to predict unmeasured modalities for unseen datasets and cell states without fine-tuning. The official DeepMind announcement says the API is available for non-commercial research and commercial use is in private preview. The authors report TenK10K causal single-cell eQTL recall of 30% vs 16% at 90% precision and directional-effect recall of 43% vs 23% at 90% accuracy. These are author-reported preprint benchmarks, not independent HRE reproductions.

Sources:
- Preprint: https://doi.org/10.64898/2026.11.11.765857
- Official model announcement: https://deepmind.google/blog/alphagenome-2-deciphering-how-cells-read-dna-to-better-understand-disease/

## Research question

Can a model use expression-derived information from a previously unseen cell state to predict held-out chromatin accessibility and variant effects in that state, without observing target-state ATAC labels or fine-tuning on the held-out study?

This is a narrower and more falsifiable claim than generic "cell-state awareness."

## Primary task

Given:
- a DNA sequence / normalized variant set;
- an expression-derived embedding or profile from a set of cells;
- no target-state ATAC labels for model fitting;

predict:
- held-out chromatin accessibility tracks or peaks;
- variant effects on accessibility and gene expression;
- uncertainty and OOD status for the state.

Predictions, molecular associations, regulatory links and perturbational effects must remain distinct.

## Mandatory baselines

- AlphaGenome 1, separately versioned.
- AlphaGenome 2, separately versioned; condition embedding provenance and API version recorded.
- nearest-cell-state / nearest-metacell transfer;
- cell-type mean and donor-averaged pseudobulk;
- expression-only linear or low-rank cross-modal mapping;
- modality-specific sequence models where input/output tasks match;
- appropriate technical replicate and uninformative negative controls.

Do not claim a matched SOTA comparison unless genome build, sequence window, variant normalization, assay, condition representation, held-out samples and evaluation metric align.

## Split and leakage rules

Primary evaluation requires:
1. donor-held-out;
2. study-held-out;
3. cell-state-held-out;
4. assay-held-out where feasible;
5. timepoint / perturbation-state-held-out for dynamic conditions.

Record and investigate overlap between:
- AG2 pretraining profiles and test datasets;
- condition encoder training profiles and test datasets;
- fine-tuning datasets and test datasets;
- target assay labels and model training or selection.

Where pretraining overlap cannot be determined, classify the result as **overlap unknown**, not zero-shot or unseen-state generalization. Keep the result descriptive and do not claim independent transfer.

## Controls

- expression embedding shuffled across states;
- cell-state labels permuted;
- target modality leaked deliberately as a positive leakage control;
- same cell type with a different state;
- same state label from a different study;
- expression-derived condition embedding with donor composition shifted;
- low-cell-count / poor-quality expression inputs;
- known technical replicates;
- nearest-state transfer and pooled mean.

## Metrics

Report separately:
- Pearson and Spearman correlations for held-out accessibility / expression;
- RMSE and variance calibration;
- causal variant recall at 90% precision;
- directional effect recall at 90% accuracy;
- calibration and precision-recall curves at additional fixed operating points;
- worst-state and worst-study performance;
- selective risk versus coverage;
- compute, memory and API cost.

The two AlphaGenome 2 headline targets are **reproduction targets** under its reported TenK10K evaluation, not universal targets:
- 30% vs 16% causal variant recall at 90% precision;
- 43% vs 23% directional effect recall at 90% accuracy.

Our stretch objective is not simply to exceed these values on a different dataset. It is to exceed them on a locked, independent, leakage-audited evaluation and then replicate in a second study.

## Failure interpretation

A failure may reflect:
- poor expression-derived state embedding;
- unmeasured modality specificity;
- donor / cohort shift;
- assay differences;
- pretraining overlap or leakage;
- low information in the source expression sample;
- true non-transferability.

Do not automatically attribute failures to model architecture.

## Access and usage

The official announcement describes AlphaGenome 2 API access for non-commercial research and commercial research in private preview. Verify current API terms, quota, data handling, output use and derivative-use restrictions before every use. AlphaGenome systems are research-only and are not validated for clinical or diagnostic use. Do not use model outputs for training another ML model where terms prohibit it.

## Claim ceiling

A successful STATE-003 result supports cross-modal prediction in tested contexts. It does not establish causal regulatory response, tissue-level benefit, clinical efficacy or a safe genome intervention.
