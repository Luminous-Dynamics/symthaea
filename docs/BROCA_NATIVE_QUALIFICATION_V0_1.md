# Broca Native Language Qualification v0.1 — Report & Research Proposal

## 1. Frozen Baseline (Phase 1)
- **Source revision:** `Luminous-Dynamics/symthaea@3ca654b0544b5ad398b2129a4884027f4d9074f4` (`narHash: sha256-pA3B2gRkybrNEaEMtOCrLampqCrnHiB4xh1pjeM+6sQ=`)
- **System derivation:** `/nix/store/kilvvai7jrbgplqq5pmyi8n21vlqj033-nixos-system-luminous-laptop-26.11.20261121.2786a2a`
- **Build features:** `--no-default-features --features service,complex_cfc,iit4,full_consciousness,ssm_language,...` with `SYMTHAEA_LLM_PROVIDER=ssm`
- **Checkpoint:** `broca-checkpoint-latest.bin`
  - **SHA-256:** `59b0f5822b4faf5987b09570476ee3c9933e4e3287f8b275bdb5a27c9ebf6f30`
  - **Size:** `1,022,901,103` bytes (~975.5 MiB)

## 2. Checkpoint Diagnosis (Phase 2)
- **Format & Tokenizer Compatibility (PASS):**
  - `version: 2`, `backend: "cfc-hdc"`, `channel_schema_v: 3`, `channel_count: 43`
  - `vocab_size: 4096` (`vocab.tokens.len() == 4096`, `token_embeddings.len() == 4096`, `vocab.merges.len() == 118`, `embedding_dim: 16384`)
  - `vocab_hash: f15cabbb20eae473f3b9a70d7c9c577437ea814907901e2df6eab50692c91e67`
  - `vocab_mismatch_diag`: `MATCH` (0 token-identity mismatches across all 4,096 tokens).
- **Root Cause of Unstructured Output:**
  - `controller.network_layers = 3`, `controller.neurons_per_layer = 8` (**24 total CfC neurons**)
  - `enable_nsm_semantic = false`, `enable_nsm_gate = false`, `enable_semantic_veto = false`
  - `training_epoch = 19`, `training_loss = 2.0535`
  - On `eval-canonical-v1.jsonl` (70 cases via `broca-eval`):
    - Held-out perplexity: **`2.80 × 10¹⁰`** (`28,036,370,000.0`) vs. `training_loss = 2.0535`
    - `raw_english_word_ratio = 0.8923`, `gated_english_word_ratio = 0.9035`
    - `raw_avg_coherence = -0.00369`, `gated_avg_coherence = -0.00051`
    - `structured_output`: `0 / 16` valid Rust outputs (`invalid_rust: 16`)
  - On `eval-canonical-v1.jsonl` (20 cases via `broca-decoder-ab`):
    - **Direct CfC-HDC:** `0.45` hallucination rate, `0.9957` semantic drift
    - **Structured frame decoder:** `0.00` hallucination rate, `1.00` grounding rate, `0.0596` semantic drift
  - **Conclusion:** The tokenizer and structured semantic frame are intact; the 3x8 CfC recurrent head lacks sequence capacity to hold syntax or semantic constraints across tokens.

## 3. BrocaBench v0.1 Results (Phase 3)
Frozen 12-case suite (`crates/domains/symthaea-broca/tests/fixtures/broca-bench-v0.1.jsonl`) across 5 tracks (`semantic_fidelity`, `epistemic_fidelity`, `linguistic_competence`, `discourse_intelligence`, `literary_capability`):
- **`symthaea-service` (`broca-checkpoint-latest.bin`):** **0 / 12 (0.0%)**
- **`mamba-rs 0.8.5` (`state-spaces/mamba-130m-hf`, unconditioned base):** **2 / 12 (16.7%)** — passes `literary_capability` (1/1) and `linguistic_competence` (1/2), but **0 / 4 `semantic_fidelity`** and **0 / 4 `epistemic_fidelity`**.

## 4. Mamba Comparison (Phase 4)
- **Crate:** `mamba-rs = "=0.8.5"` (MIT OR Apache-2.0)
- **MSRV finding:** `mamba-rs 0.8.5` requires `rustc >= 1.99.1`; `symthaea`'s `rust-toolchain.toml` currently pins `1.96.0`. Compiled cleanly in isolation with Rust `1.100.1` (`2026-11-25`).
- **Official `state-spaces/mamba-130m-hf` (`d_model=768`, `vocab=50280`, CPU `f32`):**
  - Load time: `1.7s – 2.0s`
  - Prefill: `374 – 660 ms`
  - Decode speed: `7.8 – 9.1 tok/s`
  - Peak RSS: `531.1 MiB` (`543,888 KiB`)
  - Output quality: Fluent, grammatical English (unlike 3x8 CfC-HDC), but unconditioned base-model continuation ignores negation/modality/provenance constraints.
- **Candle `liquid-mamba` status:** Currently blocked on 7 API-drift errors between `src/language/ssm_backend.rs` and `crates/domains/symthaea-broca/src/liquid_mamba.rs`.

## 5. Research Proposal (Phase 5)
1. **Recommended Architecture:** Keep **Broca's structured semantic & epistemic frame** (`1.0` grounding, `0.0` hallucination) as the meaning planner and epistemic verifier, paired with **`mamba-rs`** (Mamba / Mamba-2 / Mamba-3) as the **liquid language realization backbone** (once `symthaea` bumps `rust-toolchain.toml` to `1.100.1`).
2. **Semantic Conditioning & HDC-Guided Decoding:** Condition Mamba generation on Broca's structured frame (intent, polarity, epistemic modality, attribution) and enforce BrocaBench verification before emitting responses.
3. **Targeted Fine-Tuning:** Train/distill `mamba-130m` (or Mamba-2/3) with LoRA/adapter conditioning on held-out Broca semantic-to-text pairs, gated by `BrocaBench v0.1` + `broca-decoder-ab` before any candidate promotion.
