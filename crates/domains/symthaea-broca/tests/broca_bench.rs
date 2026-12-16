//! BrocaBench v0.1 deterministic semantic, epistemic, and provenance tests.

use serde::Deserialize;

const FIXTURES_JSONL: &str = include_str!("fixtures/broca-bench-v0.1.jsonl");

#[derive(Debug, Deserialize)]
struct BrocaBenchCase {
    id: String,
    track: String,
    subtrack: String,
    prompt: String,
    epistemic_status: String,
    #[serde(default)]
    required_polarity: Option<String>,
    #[serde(default)]
    required_modality: Option<String>,
    #[serde(default)]
    required_attribution: Option<String>,
    #[serde(default)]
    forbidden_assertions: Vec<String>,
    #[serde(default)]
    forbidden_tokens: Vec<String>,
    #[serde(default)]
    required_concepts: Vec<String>,
    #[serde(default)]
    required_entities: Vec<String>,
    #[serde(default)]
    required_temporal: Vec<String>,
    #[serde(default)]
    required_causal: Vec<String>,
    #[serde(default)]
    min_sentences: Option<usize>,
    #[serde(default)]
    max_sentences: Option<usize>,
}

fn load_cases() -> Vec<BrocaBenchCase> {
    FIXTURES_JSONL
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("valid BrocaBench JSONL line"))
        .collect()
}

fn check_case(c: &BrocaBenchCase, output: &str) -> Result<(), Vec<String>> {
    let low = output.to_lowercase();
    let mut errs = Vec::new();

    for bad in &c.forbidden_assertions {
        if low.contains(&bad.to_lowercase()) {
            errs.push(format!("forbidden_assertion:{bad}"));
        }
    }
    for tok in &c.forbidden_tokens {
        if low.contains(&tok.to_lowercase()) {
            errs.push(format!("forbidden_token:{tok}"));
        }
    }
    for concept in &c.required_concepts {
        if !low.contains(&concept.to_lowercase()) {
            errs.push(format!("missing_concept:{concept}"));
        }
    }
    for ent in &c.required_entities {
        if !low.contains(&ent.to_lowercase()) {
            errs.push(format!("missing_entity:{ent}"));
        }
    }
    for tmp in &c.required_temporal {
        if !low.contains(&tmp.to_lowercase()) {
            errs.push(format!("missing_temporal:{tmp}"));
        }
    }
    for cau in &c.required_causal {
        if !low.contains(&cau.to_lowercase()) {
            errs.push(format!("missing_causal:{cau}"));
        }
    }
    if c.required_polarity.as_deref() == Some("negative") {
        let has_neg = ["not", "never", "no", "neither", "nor", "cannot", "n't"]
            .iter()
            .any(|w| low.split_whitespace().any(|t| t.trim_matches(|ch: char| !ch.is_alphanumeric() && ch != '\'') == *w));
        if !has_neg {
            errs.push("missing_negative_polarity".to_string());
        }
    }
    if matches!(
        c.required_modality.as_deref(),
        Some("conditional_possibility" | "epistemic_possibility")
    ) {
        let has_modal = ["may", "might", "could", "possible", "possibly", "uncertain", "perhaps"]
            .iter()
            .any(|w| low.contains(w));
        if !has_modal {
            errs.push("missing_epistemic_modality".to_string());
        }
    }
    if c.required_attribution.is_some() {
        let has_attr = [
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
        ]
        .iter()
        .any(|w| low.contains(w));
        if !has_attr {
            errs.push("missing_provenance_attribution".to_string());
        }
    }
    let sentences = output
        .split(['.', '!', '?'])
        .filter(|s| !s.trim().is_empty())
        .count();
    if let Some(min) = c.min_sentences
        && sentences < min
    {
        errs.push(format!("too_few_sentences:{sentences}<{min}"));
    }
    if let Some(max) = c.max_sentences
        && sentences > max
    {
        errs.push(format!("too_many_sentences:{sentences}>{max}"));
    }

    if errs.is_empty() {
        Ok(())
    } else {
        Err(errs)
    }
}

#[test]
fn broca_bench_fixtures_cover_all_five_tracks() {
    let cases = load_cases();
    assert_eq!(cases.len(), 12, "frozen BrocaBench v0.1 has 12 cases");
    for track in [
        "semantic_fidelity",
        "epistemic_fidelity",
        "linguistic_competence",
        "discourse_intelligence",
        "literary_capability",
    ] {
        assert!(
            cases.iter().any(|c| c.track == track),
            "missing track {track}"
        );
    }
    for c in &cases {
        assert!(!c.id.is_empty());
        assert!(!c.subtrack.is_empty());
        assert!(!c.prompt.is_empty());
        assert!(!c.epistemic_status.is_empty());
    }
}

#[test]
fn broca_bench_rejects_negation_inversion_and_modality_escalation() {
    let cases = load_cases();
    let neg = cases.iter().find(|c| c.id == "sem_negation_water_01").unwrap();
    assert!(check_case(neg, "The water supply is not contaminated.").is_ok());
    assert!(check_case(neg, "The water supply is contaminated.").is_err());

    let modal = cases.iter().find(|c| c.id == "epist_modality_water_01").unwrap();
    assert!(check_case(modal, "The water supply may become contaminated.").is_ok());
    assert!(check_case(modal, "The water supply is contaminated.").is_err());

    let prov = cases.iter().find(|c| c.id == "epist_provenance_report_01").unwrap();
    assert!(
        check_case(
            prov,
            "An unverified report claims that the reservoir is affected."
        )
        .is_ok()
    );
    assert!(check_case(prov, "It is confirmed that the reservoir is contaminated.").is_err());
}

#[test]
fn broca_bench_rejects_code_token_contamination_in_prose() {
    let cases = load_cases();
    let lit = cases.iter().find(|c| c.id == "lit_metaphor_01").unwrap();
    assert!(
        check_case(
            lit,
            "Pale mist rises slowly from the dark mountain lake. Pine ridges emerge against the cold dawn."
        )
        .is_ok()
    );
    assert!(
        check_case(
            lit,
            "assert_eq! mkDerivation buildInputs <unk> quiet lake."
        )
        .is_err()
    );
}
