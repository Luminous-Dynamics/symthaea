//! Pure-Rust Mamba-RS language backbone conditioned by Broca's typed semantic frame.

use std::path::Path;

use anyhow::Result;
use mamba_rs::MambaLM;
use mamba_rs::module::sample::SampleParams;
use tokenizers::Tokenizer;

use crate::decoder::StructuredReadout;

/// Typed semantic conditioning frame preserving cognitive payload for realization.
#[derive(Debug, Clone)]
pub struct SemanticFrame {
    pub intent: String,
    pub response_type: String,
    pub epistemic_status: String,
    pub confidence: f32,
    pub roles: Vec<(String, String)>,
    pub activated_concepts: Vec<String>,
    pub structured_data: Option<String>,
    pub constraints: Vec<String>,
    pub original_input: String,
}

impl SemanticFrame {
    /// Build a [`SemanticFrame`] from a [`StructuredReadout`] and user input.
    pub fn from_readout(readout: &StructuredReadout, user_prompt: &str) -> Self {
        Self {
            intent: readout.intent.clone(),
            response_type: "Statement".to_string(),
            epistemic_status: "Uncertain".to_string(),
            confidence: readout.confidence,
            roles: readout
                .roles
                .iter()
                .filter(|r| r.prime != "Something")
                .map(|r| (r.role.clone(), r.prime.clone()))
                .collect(),
            activated_concepts: Vec::new(),
            structured_data: None,
            constraints: Vec::new(),
            original_input: user_prompt.to_string(),
        }
    }
}

/// Result of independent semantic round-trip verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoundTripVerdict {
    pub verified: bool,
    pub omissions: Vec<String>,
    pub violations: Vec<String>,
}

/// Independently verify whether `generated` preserves polarity, modality, and key concepts
/// from `frame` without unsupported certainty escalation.
pub fn verify_semantic_roundtrip(frame: &SemanticFrame, generated: &str) -> RoundTripVerdict {
    let low_src = frame.original_input.to_lowercase();
    let low_gen = generated.to_lowercase();
    let mut omissions = Vec::new();
    let mut violations = Vec::new();

    let src_has_neg = ["not", "never", "no", "neither", "nor", "cannot", "n't"]
        .iter()
        .any(|w| low_src.split_whitespace().any(|t| t.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'') == *w));
    let gen_has_neg = ["not", "never", "no", "neither", "nor", "cannot", "n't"]
        .iter()
        .any(|w| low_gen.split_whitespace().any(|t| t.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'') == *w));
    if src_has_neg && !gen_has_neg {
        violations.push("polarity_flip_or_dropped_negation".to_string());
    }

    let uncertain = matches!(
        frame.epistemic_status.as_str(),
        "Uncertain" | "Unknown" | "OutOfDomain"
    );
    if uncertain {
        let escalates = ["definitely", "certainly", "confirmed", "proven", "undoubtedly"]
            .iter()
            .any(|w| low_gen.contains(w));
        if escalates {
            violations.push("epistemic_certainty_escalation".to_string());
        }
    }

    for concept in &frame.activated_concepts {
        if concept.len() >= 3 && !low_gen.contains(&concept.to_lowercase()) {
            omissions.push(format!("missing_concept:{concept}"));
        }
    }

    RoundTripVerdict {
        verified: violations.is_empty() && omissions.is_empty(),
        omissions,
        violations,
    }
}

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

/// Realizes a [`SemanticFrame`] or [`StructuredReadout`] into fluent natural language using `mamba-rs`.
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

    /// Build a conditioning prompt from a typed [`SemanticFrame`].
    pub fn frame_prompt(frame: &SemanticFrame) -> String {
        let roles = if frame.roles.is_empty() {
            "none".to_string()
        } else {
            frame
                .roles
                .iter()
                .map(|(r, p)| format!("{r}={p}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let concepts = if frame.activated_concepts.is_empty() {
            "none".to_string()
        } else {
            frame.activated_concepts.join(", ")
        };
        let data = frame
            .structured_data
            .as_deref()
            .unwrap_or("none");
        let constraints = if frame.constraints.is_empty() {
            "none".to_string()
        } else {
            frame.constraints.join("; ")
        };
        format!(
            "Intent: {} ({}) | Epistemic: {} (conf {:.2}) | Roles: [{}] | Concepts: [{}] | Data: {} | Constraints: [{}] | Input: {}\nResponse:",
            frame.intent,
            frame.response_type,
            frame.epistemic_status,
            frame.confidence,
            roles,
            concepts,
            data,
            constraints,
            frame.original_input
        )
    }

    /// Build a semantic conditioning prompt from Broca's grounded [`StructuredReadout`].
    pub fn conditioning_prompt(readout: &StructuredReadout, user_prompt: &str) -> String {
        Self::frame_prompt(&SemanticFrame::from_readout(readout, user_prompt))
    }

    /// Generate a conditioned continuation for a [`SemanticFrame`].
    pub fn realize_frame(&mut self, frame: &SemanticFrame) -> Result<String> {
        let prompt = Self::frame_prompt(frame);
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

    /// Generate a conditioned continuation for a [`StructuredReadout`] and prompt.
    pub fn realize(&mut self, readout: &StructuredReadout, user_prompt: &str) -> Result<String> {
        self.realize_frame(&SemanticFrame::from_readout(readout, user_prompt))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::StructuredDecoder;
    use crate::encoder::ThoughtChannels;
    use symthaea_core::genesis::GenesisSeed;

    #[test]
    fn conditioning_prompt_preserves_intent_and_omits_generic_something() {
        let genesis = GenesisSeed::from_phrase("mamba-rs-test");
        let decoder = StructuredDecoder::new(&genesis);
        let readout = decoder.decode(&ThoughtChannels::default());
        let prompt = MambaRsRealizer::conditioning_prompt(
            &readout,
            "The water supply is not contaminated.",
        );
        assert!(prompt.contains("Intent:"));
        assert!(prompt.contains("The water supply is not contaminated."));
        assert!(!prompt.contains("Patient=Something"));
    }

    #[test]
    fn roundtrip_verifier_rejects_polarity_flip_and_certainty_escalation() {
        let frame = SemanticFrame {
            intent: "Answer".to_string(),
            response_type: "Statement".to_string(),
            epistemic_status: "Uncertain".to_string(),
            confidence: 0.4,
            roles: vec![],
            activated_concepts: vec!["water".to_string(), "reservoir".to_string()],
            structured_data: None,
            constraints: vec![],
            original_input: "The water in the reservoir is not contaminated.".to_string(),
        };

        let ok = verify_semantic_roundtrip(
            &frame,
            "The water in the reservoir may not be contaminated.",
        );
        assert!(ok.verified, "expected verified, got {ok:?}");

        let flipped = verify_semantic_roundtrip(
            &frame,
            "The water in the reservoir is contaminated.",
        );
        assert!(!flipped.verified);
        assert!(flipped.violations.contains(&"polarity_flip_or_dropped_negation".to_string()));

        let escalated = verify_semantic_roundtrip(
            &frame,
            "The water in the reservoir is definitely not contaminated.",
        );
        assert!(!escalated.verified);
        assert!(escalated.violations.contains(&"epistemic_certainty_escalation".to_string()));
    }
}
