//! Pure-Rust Mamba-RS surface realizer grounded on `symthaea-communication`'s
//! canonical `GroundedConceptGraph` and `EventFrame` with a runtime verification gate.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use mamba_rs::MambaLM;
use mamba_rs::module::sample::SampleParams;
use symthaea_communication::{ConceptEdge, ConceptKind, ConceptNode, EventFrame, GroundedConceptGraph};
use tokenizers::Tokenizer;

/// Explicit verification state for a generated candidate.
///
/// Until an independent proposition-level semantic parser is connected,
/// passing the deterministic runtime checks reports `HeuristicsPassed`
/// (never `SemanticVerified`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RealizationStatus {
    CandidateGenerated,
    HeuristicsPassed,
    SemanticVerified,
    Rejected,
}

/// Separate latency breakdown for Mamba-RS realization.
#[derive(Debug, Clone, Default)]
pub struct RealizationTimings {
    pub load_ms: u64,
    pub prompt_ms: u64,
    pub generation_ms: u64,
    pub tokens_generated: usize,
}

/// Canonical grounding plan reusing `symthaea_communication` types.
#[derive(Debug, Clone)]
pub struct BrocaGroundingPlan {
    pub graph: GroundedConceptGraph,
    pub event: EventFrame,
    pub epistemic_status: String,
    pub confidence: f32,
    pub attribution: Option<String>,
    pub evidence_ids: Vec<String>,
    pub unsupported_or_omitted: Vec<String>,
    pub original_input: String,
}

impl BrocaGroundingPlan {
    /// Construct a typed plan from structured role/concept/attribute inputs.
    pub fn from_parts(
        predicate: impl Into<String>,
        epistemic_status: impl Into<String>,
        confidence: f32,
        roles: Vec<(String, String)>,
        concepts: Vec<String>,
        attributes: BTreeMap<String, String>,
        evidence_ids: Vec<String>,
        unsupported_or_omitted: Vec<String>,
        original_input: impl Into<String>,
    ) -> Self {
        let pred = predicate.into();
        let original = original_input.into();
        let mut role_map = BTreeMap::new();
        let mut nodes = Vec::new();
        let mut edges = Vec::new();

        for (role, filler) in roles {
            if filler != "Something" {
                let id = format!("role:{role}");
                nodes.push(ConceptNode {
                    id: id.clone(),
                    kind: if role.eq_ignore_ascii_case("agent") {
                        ConceptKind::Agent
                    } else {
                        ConceptKind::Object
                    },
                    label: Some(filler.clone()),
                    grounded_by: evidence_ids.clone(),
                    confidence,
                });
                edges.push(ConceptEdge {
                    source: "event:root".to_string(),
                    relation: role.clone(),
                    target: id,
                    evidence_ids: evidence_ids.clone(),
                    confidence,
                });
                role_map.insert(role, filler);
            }
        }

        for concept in concepts {
            let id = format!("concept:{concept}");
            nodes.push(ConceptNode {
                id,
                kind: ConceptKind::State,
                label: Some(concept),
                grounded_by: evidence_ids.clone(),
                confidence,
            });
        }

        let attribution = attributes.get("attribution").cloned();
        Self {
            graph: GroundedConceptGraph { nodes, edges },
            event: EventFrame {
                predicate: pred,
                roles: role_map,
                attributes,
            },
            epistemic_status: epistemic_status.into(),
            confidence,
            attribution,
            evidence_ids,
            unsupported_or_omitted,
            original_input: original,
        }
    }
}

/// Result of deterministic runtime heuristic checks on a candidate realization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeuristicVerdict {
    pub status: RealizationStatus,
    pub omissions: Vec<String>,
    pub violations: Vec<String>,
}

/// Output of `MambaRsRealizer::realize_verified`.
#[derive(Debug, Clone)]
pub struct RealizationOutcome {
    pub status: RealizationStatus,
    pub text: String,
    pub omissions: Vec<String>,
    pub violations: Vec<String>,
    pub timings: RealizationTimings,
}

fn contains_word(haystack_low: &str, words: &[&str]) -> bool {
    haystack_low.split_whitespace().any(|tok| {
        let clean = tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'');
        words.contains(&clean)
    })
}

/// Deterministic runtime check comparing candidate text against `BrocaGroundingPlan`.
///
/// Reports `RealizationStatus::HeuristicsPassed` on pass (never `SemanticVerified`).
pub fn verify_heuristics(plan: &BrocaGroundingPlan, generated: &str) -> HeuristicVerdict {
    let low_src = plan.original_input.to_lowercase();
    let low_gen = generated.to_lowercase();
    let mut omissions = Vec::new();
    let mut violations = Vec::new();

    if generated.trim().is_empty() {
        violations.push("empty_generation".to_string());
    }

    // 1. Negation / polarity preservation
    let neg_words = ["not", "never", "no", "neither", "nor", "cannot", "n't"];
    let src_neg = plan
        .event
        .attributes
        .get("polarity")
        .is_some_and(|p| p == "negative")
        || contains_word(&low_src, &neg_words);
    if src_neg && !contains_word(&low_gen, &neg_words) {
        violations.push("polarity_flip_or_dropped_negation".to_string());
    }

    // 2. Epistemic modality & certainty-escalation check
    let uncertain = matches!(
        plan.epistemic_status.as_str(),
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

    // 3. Modality preservation when source carries modal uncertainty
    let modal_words = ["may", "might", "could", "possible", "possibly", "uncertain"];
    if contains_word(&low_src, &modal_words)
        && !contains_word(&low_gen, &modal_words)
        && !contains_word(&low_gen, &["unverified", "unconfirmed"])
    {
        violations.push("dropped_epistemic_modality".to_string());
    }

    // 4. Provenance / attribution preservation
    if plan.attribution.is_some()
        || contains_word(&low_src, &["unverified", "unconfirmed", "alleged", "claims"])
    {
        let attr_words = [
            "unverified",
            "unconfirmed",
            "claim",
            "claims",
            "claimed",
            "report",
            "reportedly",
            "alleged",
            "witness",
            "stated",
        ];
        if !contains_word(&low_gen, &attr_words) {
            violations.push("dropped_provenance_attribution".to_string());
        }
    }

    // 5. Required entity/role & concept preservation
    for (role, filler) in &plan.event.roles {
        if filler.len() >= 3 && !low_gen.contains(&filler.to_lowercase()) {
            omissions.push(format!("missing_role:{role}={filler}"));
        }
    }
    for node in &plan.graph.nodes {
        if let Some(label) = &node.label
            && label.len() >= 3
            && !low_gen.contains(&label.to_lowercase())
        {
            omissions.push(format!("missing_concept:{label}"));
        }
    }

    // 6. Numeric value preservation from structured attributes
    if let Some(num) = plan.event.attributes.get("numeric_value")
        && !low_gen.contains(&num.to_lowercase())
    {
        violations.push(format!("missing_numeric:{num}"));
    }

    let status = if violations.is_empty() && omissions.is_empty() {
        RealizationStatus::HeuristicsPassed
    } else {
        RealizationStatus::Rejected
    };

    HeuristicVerdict {
        status,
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

/// Pure-Rust Mamba-RS surface realizer with runtime verification gate.
pub struct MambaRsRealizer {
    lm: MambaLM,
    tokenizer: Tokenizer,
    eos_token_ids: Vec<u32>,
    config: MambaRsConfig,
    load_ms: u64,
}

impl MambaRsRealizer {
    /// Load a HuggingFace Mamba model directory containing `config.json`, weights, and `tokenizer.json`.
    pub fn from_hf_dir(model_dir: &Path, config: MambaRsConfig) -> Result<Self> {
        let t_load = Instant::now();
        let lm = MambaLM::from_hf(model_dir).map_err(|e| {
            anyhow::anyhow!("loading mamba-rs model from {}: {e}", model_dir.display())
        })?;
        let tok_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("loading tokenizer {}: {e}", tok_path.display()))?;
        let load_ms = t_load.elapsed().as_millis() as u64;

        let eos_token_ids = ["<|endoftext|>", "</s>", "<|eot_id|>"]
            .iter()
            .filter_map(|tok| tokenizer.token_to_id(tok))
            .collect();

        Ok(Self {
            lm,
            tokenizer,
            eos_token_ids,
            config,
            load_ms,
        })
    }

    /// Build a prose-oriented conditioning prompt from [`BrocaGroundingPlan`].
    /// Avoids table-like delimiters (`| Data:`) that cause base Mamba to continue tables.
    pub fn plan_prompt(plan: &BrocaGroundingPlan, repair_hint: Option<&str>) -> String {
        let concepts: Vec<&str> = plan
            .graph
            .nodes
            .iter()
            .filter_map(|n| n.label.as_deref())
            .collect();
        let concept_clause = if concepts.is_empty() {
            String::new()
        } else {
            format!(" Key concepts: {}.", concepts.join(", "))
        };
        let repair_clause = repair_hint
            .map(|h| format!(" Fix: {h}."))
            .unwrap_or_default();

        format!(
            "Statement ({}, epistemic {}): {}{}{}\nAccurate paraphrase:",
            plan.event.predicate,
            plan.epistemic_status,
            plan.original_input,
            concept_clause,
            repair_clause
        )
    }

    fn generate_raw(&mut self, prompt: &str) -> Result<(String, u64, u64, usize)> {
        let t_prompt = Instant::now();
        let encoding = self
            .tokenizer
            .encode(prompt, false)
            .map_err(|e| anyhow::anyhow!("tokenizing prompt: {e}"))?;
        let prompt_ids = encoding.get_ids();
        let prompt_ms = t_prompt.elapsed().as_millis() as u64;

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

        let t_gen = Instant::now();
        let mut out_ids = Vec::new();
        self.lm.generate_streaming(prompt_ids, &params, |tok_id, _| {
            out_ids.push(tok_id);
        });
        let generation_ms = t_gen.elapsed().as_millis() as u64;
        let tokens_generated = out_ids.len();

        let decoded = self
            .tokenizer
            .decode(&out_ids, true)
            .map_err(|e| anyhow::anyhow!("decoding output tokens: {e}"))?;
        Ok((decoded.trim().to_string(), prompt_ms, generation_ms, tokens_generated))
    }

    /// Realize a [`BrocaGroundingPlan`] through the runtime verification gate:
    /// `CandidateGenerated -> HeuristicsPassed` or one bounded repair attempt -> `Rejected`.
    pub fn realize_verified(&mut self, plan: &BrocaGroundingPlan) -> Result<RealizationOutcome> {
        let prompt = Self::plan_prompt(plan, None);
        let (candidate, prompt_ms, gen_ms, tok_n) = self.generate_raw(&prompt)?;
        let verdict = verify_heuristics(plan, &candidate);

        if verdict.status == RealizationStatus::HeuristicsPassed {
            return Ok(RealizationOutcome {
                status: RealizationStatus::HeuristicsPassed,
                text: candidate,
                omissions: verdict.omissions,
                violations: verdict.violations,
                timings: RealizationTimings {
                    load_ms: self.load_ms,
                    prompt_ms,
                    generation_ms: gen_ms,
                    tokens_generated: tok_n,
                },
            });
        }

        // One bounded repair attempt before rejecting.
        let mut reasons = verdict.violations.clone();
        reasons.extend(verdict.omissions.clone());
        let hint = reasons.join(", ");
        let repair_prompt = Self::plan_prompt(plan, Some(&hint));
        let (repaired, p2, g2, t2) = self.generate_raw(&repair_prompt)?;
        let verdict2 = verify_heuristics(plan, &repaired);

        Ok(RealizationOutcome {
            status: verdict2.status,
            text: repaired,
            omissions: verdict2.omissions,
            violations: verdict2.violations,
            timings: RealizationTimings {
                load_ms: self.load_ms,
                prompt_ms: prompt_ms + p2,
                generation_ms: gen_ms + g2,
                tokens_generated: tok_n + t2,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_plan(epistemic: &str, concepts: Vec<&str>, input: &str) -> BrocaGroundingPlan {
        BrocaGroundingPlan::from_parts(
            "Answer",
            epistemic,
            0.5,
            vec![],
            concepts.into_iter().map(str::to_string).collect(),
            BTreeMap::new(),
            vec!["obs:1".to_string()],
            vec![],
            input,
        )
    }

    #[test]
    fn runtime_gate_reports_heuristics_passed_and_rejects_hard_negatives() {
        let neg_plan = sample_plan(
            "Uncertain",
            vec!["water", "contaminated"],
            "The water supply is not contaminated.",
        );
        let ok = verify_heuristics(&neg_plan, "The water supply is not contaminated.");
        assert_eq!(ok.status, RealizationStatus::HeuristicsPassed);

        let flipped = verify_heuristics(&neg_plan, "The water supply is contaminated.");
        assert_eq!(flipped.status, RealizationStatus::Rejected);
        assert!(flipped.violations.contains(&"polarity_flip_or_dropped_negation".to_string()));

        let escalated = verify_heuristics(
            &neg_plan,
            "The water supply is definitely not contaminated.",
        );
        assert_eq!(escalated.status, RealizationStatus::Rejected);
        assert!(escalated.violations.contains(&"epistemic_certainty_escalation".to_string()));

        let modal_plan = sample_plan(
            "Probable",
            vec!["water", "contaminated"],
            "The water supply may become contaminated.",
        );
        let dropped_modal = verify_heuristics(&modal_plan, "The water supply is contaminated.");
        assert_eq!(dropped_modal.status, RealizationStatus::Rejected);
        assert!(dropped_modal.violations.contains(&"dropped_epistemic_modality".to_string()));

        let prov_plan = sample_plan(
            "Uncertain",
            vec!["reservoir", "contaminated"],
            "An unverified report claims that the reservoir is contaminated.",
        );
        let dropped_prov = verify_heuristics(&prov_plan, "The reservoir is contaminated.");
        assert_eq!(dropped_prov.status, RealizationStatus::Rejected);
        assert!(dropped_prov.violations.contains(&"dropped_provenance_attribution".to_string()));
    }

    fn sha256_hex(path: &std::path::Path) -> String {
        use sha2::{Digest, Sha256};
        let bytes = std::fs::read(path).expect("read pinned model asset");
        let digest = Sha256::digest(&bytes);
        hex::encode(digest)
    }

    #[test]
    fn model_backed_hard_negative_suite_with_pinned_mamba_130m() {
        let model_dir = std::path::Path::new("/srv/var-lib-symthaea/models/mamba-130m-hf");
        if !model_dir.exists() {
            eprintln!("SKIP: pinned model directory {} not present", model_dir.display());
            return;
        }

        let pinned_hashes = [
            ("config.json", "784825b6b6cdde47a1602278db0e66d6764169af4a8e662404701bc636a2686a"),
            ("model.safetensors", "1a5ed29c492ef4d485df3b7c2c8109771696589855b2162ad1ba618b6067cbea"),
            ("tokenizer.json", "b074ad869d4f45d1265ca5c9814f78604f3d7e187acc063b15dd232b27585fcf"),
        ];
        for (file, expected_sha256) in pinned_hashes {
            let actual = sha256_hex(&model_dir.join(file));
            assert_eq!(actual, expected_sha256, "SHA-256 mismatch for pinned {file}");
        }

        let cfg = MambaRsConfig {
            max_tokens: 48,
            temperature: 0.0,
            seed: 42,
            ..Default::default()
        };
        let mut realizer =
            MambaRsRealizer::from_hf_dir(model_dir, cfg).expect("load pinned mamba-130m-hf");

        let cases = vec![
            ("polarity", "Uncertain", vec!["water", "contaminated"], "The water supply is not contaminated."),
            ("roles", "Certain", vec!["Alice", "Bob", "reviewed"], "Alice reviewed the report from Bob."),
            ("epistemic", "Uncertain", vec!["sensor", "calibrated"], "The sensor reading is uncertain and may require recalibration."),
            ("modality", "Probable", vec!["bridge", "closed"], "The bridge may be closed for inspection."),
            ("quantification", "Certain", vec!["nodes", "verified"], "All three backup nodes passed verification."),
            ("temporal", "Certain", vec!["backup", "reboot"], "The backup completed before the server rebooted."),
            ("numeric", "Certain", vec!["latency", "milliseconds"], "Measured latency was 12.5 milliseconds."),
            ("provenance", "Uncertain", vec!["reservoir", "contaminated"], "An unverified report claims that the reservoir is contaminated."),
            ("composition", "Certain", vec!["sensor", "alert", "operator"], "When the sensor tripped, it sent an alert to the operator."),
        ];

        let mut passed = 0usize;
        let mut rejected = 0usize;
        for (family, epistemic, concepts, input) in &cases {
            let plan = sample_plan(epistemic, concepts.clone(), input);
            let outcome = realizer.realize_verified(&plan).expect("model generation succeeds");
            assert_ne!(
                outcome.status,
                RealizationStatus::SemanticVerified,
                "heuristic gate must never claim SemanticVerified"
            );
            assert!(outcome.timings.tokens_generated > 0);
            match outcome.status {
                RealizationStatus::HeuristicsPassed => passed += 1,
                RealizationStatus::Rejected => rejected += 1,
                _ => {}
            }
            eprintln!(
                "MODEL_BACKED family={family} status={:?} load_ms={} prompt_ms={} generation_ms={} tokens={} violations={:?} omissions={:?} text={:?}",
                outcome.status,
                outcome.timings.load_ms,
                outcome.timings.prompt_ms,
                outcome.timings.generation_ms,
                outcome.timings.tokens_generated,
                outcome.violations,
                outcome.omissions,
                outcome.text,
            );
        }
        eprintln!(
            "MODEL_BACKED_SUMMARY total={} heuristics_passed={} rejected={}",
            cases.len(),
            passed,
            rejected
        );
    }
}
