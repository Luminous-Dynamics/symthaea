//! Pure-Rust Mamba-RS language backbone conditioned by Broca's structured semantic frame.

use std::path::Path;

use anyhow::Result;
use mamba_rs::MambaLM;
use mamba_rs::module::sample::SampleParams;
use tokenizers::Tokenizer;

use crate::decoder::StructuredReadout;

/// Configuration for [`MambaRsRealizer`].
#[derive(Debug, Clone)]
pub struct MambaRsConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub max_tokens: usize,
    pub seed: u64,
}

impl Default for MambaRsConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            repetition_penalty: 1.1,
            max_tokens: 96,
            seed: 42,
        }
    }
}

/// Realizes a [`StructuredReadout`] into fluent natural language using `mamba-rs`.
pub struct MambaRsRealizer {
    lm: MambaLM,
    tokenizer: Tokenizer,
    eos_token_ids: Vec<u32>,
    config: MambaRsConfig,
}

impl MambaRsRealizer {
    /// Load a HuggingFace Mamba model directory containing `config.json`, weights, and `tokenizer.json`.
    pub fn from_hf_dir(model_dir: &Path, config: MambaRsConfig) -> Result<Self> {
        let lm = MambaLM::from_hf(model_dir).map_err(|e| {
            anyhow::anyhow!("loading mamba-rs model from {}: {e}", model_dir.display())
        })?;
        let tok_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("loading tokenizer {}: {e}", tok_path.display()))?;

        let eos_token_ids = ["<|endoftext|>", "</s>", "<|eot_id|>"]
            .iter()
            .filter_map(|tok| tokenizer.token_to_id(tok))
            .collect();

        Ok(Self {
            lm,
            tokenizer,
            eos_token_ids,
            config,
        })
    }

    /// Build a semantic conditioning prompt from Broca's grounded [`StructuredReadout`].
    pub fn conditioning_prompt(readout: &StructuredReadout, user_prompt: &str) -> String {
        let roles = readout
            .roles
            .iter()
            .map(|r| format!("{}={}", r.role, r.prime))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "Intent: {} | Confidence: {:.2} | Roles: [{}] | Grounded: {}\nResponse:",
            readout.intent, readout.confidence, roles, user_prompt
        )
    }

    /// Generate a conditioned continuation for a [`StructuredReadout`] and prompt.
    pub fn realize(&mut self, readout: &StructuredReadout, user_prompt: &str) -> Result<String> {
        let prompt = Self::conditioning_prompt(readout, user_prompt);
        let encoding = self
            .tokenizer
            .encode(prompt.as_str(), false)
            .map_err(|e| anyhow::anyhow!("tokenizing prompt: {e}"))?;
        let prompt_ids = encoding.get_ids();

        let params = SampleParams {
            temperature: self.config.temperature,
            top_k: self.config.top_k,
            top_p: self.config.top_p,
            min_p: self.config.min_p,
            repetition_penalty: self.config.repetition_penalty,
            max_tokens: self.config.max_tokens,
            eos_token_ids: self.eos_token_ids.clone(),
            seed: self.config.seed,
        };

        let mut out_ids = Vec::new();
        self.lm.generate_streaming(prompt_ids, &params, |tok_id, _| {
            out_ids.push(tok_id);
        });

        let decoded = self
            .tokenizer
            .decode(&out_ids, true)
            .map_err(|e| anyhow::anyhow!("decoding output tokens: {e}"))?;
        Ok(decoded.trim().to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::StructuredDecoder;
    use crate::encoder::ThoughtChannels;
    use symthaea_core::genesis::GenesisSeed;

    #[test]
    fn conditioning_prompt_preserves_intent_and_roles() {
        let genesis = GenesisSeed::from_phrase("mamba-rs-test");
        let decoder = StructuredDecoder::new(&genesis);
        let readout = decoder.decode(&ThoughtChannels::default());
        let prompt = MambaRsRealizer::conditioning_prompt(
            &readout,
            "The water supply is not contaminated.",
        );
        assert!(prompt.contains("Intent:"));
        assert!(prompt.contains("The water supply is not contaminated."));
    }
}
