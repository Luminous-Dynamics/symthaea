//! Modality-parity sidecar for MEL-HEAR-009.
//!
//! The existing MEL-HEAR-009 validator remains authoritative for its five
//! matched conditions. This module validates only three additional modality
//! conditions and their linkage to the exact base panel.

use mel_hear_009_qualifier::{
    AuditReport, ConditionKind, Panel, Prediction, ReferenceDisposition, audit_panel,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

const DIGEST_LEN: usize = 64;
pub const SIDECAR_SCHEMA_V0: &str = "mel-hear-030-modality-parity-sidecar-v0";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModalityArmKind {
    MusicTextOnly,
    YokedMusicTextOnly,
    AudioPlusMusicText,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranscriptProvenanceClass {
    SyntheticGoldSymbolic,
    HumanTranscribed,
    AutomaticTranscription,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranscriptFormat {
    MidiText,
    EventSequenceText,
    HumanScoreText,
    MusicXmlText,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sidecar {
    pub schema_version: String,
    pub benchmark_id: String,
    pub sidecar_id: String,
    /// SHA-256 of base_panel serialized as canonical serde_json::Value bytes.
    pub base_panel_sha256: String,
    pub base_panel: Value,
    pub max_yoked_token_count_delta: u32,
    pub conditions: Vec<ModalityCondition>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModalityCondition {
    pub kind: ModalityArmKind,
    pub model_identity_sha256: String,
    pub runtime_identity_sha256: String,
    pub system_prompt_sha256: String,
    pub adapter_identity_sha256: String,
    pub decoding_config_sha256: String,
    pub question_sha256: String,
    pub budget_profile_sha256: String,
    pub execution_receipt_sha256: String,
    pub input_context_sha256: String,
    pub transcript_sha256: String,
    pub transcript_source_item_id: String,
    pub transcript_source_work_lineage_sha256: String,
    pub transcript_provenance_class: TranscriptProvenanceClass,
    pub transcript_format: TranscriptFormat,
    pub transcript_token_count: u32,
    pub transcript_length_band_id: String,
    pub text_evidence_manifest_sha256: String,
    pub rights_purpose_manifest_sha256: String,
    pub evaluation_permitted: bool,
    pub audio_evidence_manifest_sha256: Option<String>,
    pub reference_visibility_audit_sha256: String,
    pub answer_label_exposed: bool,
    pub prediction: Prediction,
    pub prediction_confidence: Option<f64>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ModalityArmOutcome {
    pub kind: ModalityArmKind,
    pub model_identity_sha256: String,
    pub runtime_identity_sha256: String,
    pub system_prompt_sha256: String,
    pub adapter_identity_sha256: String,
    pub decoding_config_sha256: String,
    pub question_sha256: String,
    pub budget_profile_sha256: String,
    pub execution_receipt_sha256: String,
    pub input_context_sha256: String,
    pub transcript_sha256: String,
    pub transcript_source_item_id: String,
    pub transcript_source_work_lineage_sha256: String,
    pub transcript_provenance_class: TranscriptProvenanceClass,
    pub transcript_format: TranscriptFormat,
    pub transcript_token_count: u32,
    pub transcript_length_band_id: String,
    pub text_evidence_manifest_sha256: String,
    pub rights_purpose_manifest_sha256: String,
    pub reference_visibility_audit_sha256: String,
    pub prediction: Prediction,
    pub prediction_correct: Option<bool>,
    pub prediction_confidence: Option<f64>,
    pub audio_evidence_manifest_sha256: Option<String>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ModalityContrasts {
    /// Correctness(text-only) minus correctness(no-evidence).
    pub symbolic_text_increment: Option<i8>,
    /// Correctness(raw-audio) minus correctness(no-evidence).
    pub acoustic_increment: Option<i8>,
    /// Correctness(target text) minus correctness(yoked text).
    pub yoking_penalty: Option<i8>,
    /// Correctness(audio+target text) minus correctness(raw-audio).
    pub fusion_increment: Option<i8>,
    /// Correctness(target text) minus correctness(oracle symbolic).
    pub text_vs_oracle: Option<i8>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ModalityParityReport {
    pub schema: String,
    pub sidecar_id: String,
    pub base_panel_sha256: String,
    pub base_panel_id: String,
    pub item_id: String,
    pub target_property: mel_hear_009_qualifier::TargetProperty,
    pub reference_scorable: bool,
    pub base_report: AuditReport,
    pub modality_arms: Vec<ModalityArmOutcome>,
    pub contrasts: ModalityContrasts,
    pub claim_boundary: String,
}

fn is_sha256(value: &str) -> bool {
    value.len() == DIGEST_LEN
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn require_sha256(value: &str, field: &str) -> Result<(), String> {
    if is_sha256(value) {
        Ok(())
    } else {
        Err(format!("{field} must be a lowercase SHA-256 digest"))
    }
}

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn require_nonempty(value: &str, field: &str) -> Result<(), String> {
    if value.trim().is_empty() {
        Err(format!("{field} must not be empty"))
    } else {
        Ok(())
    }
}

fn identity_matches_raw(
    condition: &ModalityCondition,
    raw: &mel_hear_009_qualifier::Condition,
) -> bool {
    condition.model_identity_sha256 == raw.model_identity_sha256
        && condition.runtime_identity_sha256 == raw.runtime_identity_sha256
        && condition.system_prompt_sha256 == raw.system_prompt_sha256
        && condition.adapter_identity_sha256 == raw.adapter_identity_sha256
        && condition.decoding_config_sha256 == raw.decoding_config_sha256
}

fn prediction_correct(prediction: Prediction, reference: ReferenceDisposition) -> Option<bool> {
    match reference {
        ReferenceDisposition::Same => Some(prediction == Prediction::Same),
        ReferenceDisposition::Different => Some(prediction == Prediction::Different),
        ReferenceDisposition::Ambiguous | ReferenceDisposition::NotEstimable => None,
    }
}

fn correctness_delta(left: Option<bool>, right: Option<bool>) -> Option<i8> {
    Some((if left? { 1i8 } else { 0i8 }) - (if right? { 1i8 } else { 0i8 }))
}

pub fn audit_sidecar(sidecar: &Sidecar) -> Result<ModalityParityReport, String> {
    if sidecar.schema_version != SIDECAR_SCHEMA_V0 {
        return Err("unsupported modality sidecar schema version".to_owned());
    }
    if sidecar.benchmark_id != "MEL-MODALITY-PARITY" {
        return Err("unexpected modality benchmark identifier".to_owned());
    }
    require_nonempty(&sidecar.sidecar_id, "sidecar_id")?;
    require_sha256(&sidecar.base_panel_sha256, "base_panel_sha256")?;
    if sidecar.max_yoked_token_count_delta > 128 {
        return Err("max_yoked_token_count_delta exceeds the v0 limit".to_owned());
    }

    // serde_json::Value uses deterministic key ordering in this crate profile.
    // Hash the parsed value, not caller-provided formatting or whitespace.
    let canonical_base = serde_json::to_vec(&sidecar.base_panel)
        .map_err(|error| format!("could not canonicalize base panel: {error}"))?;
    if sha256(&canonical_base) != sidecar.base_panel_sha256 {
        return Err("base panel digest does not match the embedded panel".to_owned());
    }

    let base_panel: Panel = serde_json::from_value(sidecar.base_panel.clone())
        .map_err(|error| format!("embedded base panel does not parse: {error}"))?;
    let base_report = audit_panel(&base_panel)
        .map_err(|error| format!("MEL-HEAR-009 base panel rejected: {error}"))?;

    if sidecar.conditions.len() != 3 {
        return Err("v0 requires exactly three modality sidecar arms".to_owned());
    }

    let mut by_kind = BTreeMap::new();
    for condition in &sidecar.conditions {
        for (value, name) in [
            (&condition.model_identity_sha256, "model_identity_sha256"),
            (
                &condition.runtime_identity_sha256,
                "runtime_identity_sha256",
            ),
            (&condition.system_prompt_sha256, "system_prompt_sha256"),
            (
                &condition.adapter_identity_sha256,
                "adapter_identity_sha256",
            ),
            (&condition.decoding_config_sha256, "decoding_config_sha256"),
            (&condition.question_sha256, "question_sha256"),
            (&condition.budget_profile_sha256, "budget_profile_sha256"),
            (
                &condition.execution_receipt_sha256,
                "execution_receipt_sha256",
            ),
            (&condition.input_context_sha256, "input_context_sha256"),
            (&condition.transcript_sha256, "transcript_sha256"),
            (
                &condition.transcript_source_work_lineage_sha256,
                "transcript_source_work_lineage_sha256",
            ),
            (
                &condition.text_evidence_manifest_sha256,
                "text_evidence_manifest_sha256",
            ),
            (
                &condition.rights_purpose_manifest_sha256,
                "rights_purpose_manifest_sha256",
            ),
            (
                &condition.reference_visibility_audit_sha256,
                "reference_visibility_audit_sha256",
            ),
        ] {
            require_sha256(value, name)?;
        }
        require_nonempty(
            &condition.transcript_source_item_id,
            "transcript_source_item_id",
        )?;
        require_nonempty(
            &condition.transcript_length_band_id,
            "transcript_length_band_id",
        )?;
        if condition.question_sha256 != base_panel.question_sha256 {
            return Err("modality arm question differs from the base panel question".to_owned());
        }
        if condition.budget_profile_sha256 != base_panel.matched_budget_profile_sha256 {
            return Err("modality arm budget differs from the base panel budget".to_owned());
        }
        if !condition.evaluation_permitted {
            return Err(
                "transcript rights manifest does not declare evaluation permitted".to_owned(),
            );
        }
        if condition.answer_label_exposed {
            return Err("reference answer/label exposure is forbidden".to_owned());
        }
        if let Some(confidence) = condition.prediction_confidence
            && (!confidence.is_finite() || !(0.0..=1.0).contains(&confidence))
        {
            return Err("prediction_confidence must be finite and in [0,1]".to_owned());
        }
        if by_kind.insert(condition.kind, condition).is_some() {
            return Err("modality condition kinds must be unique".to_owned());
        }
    }

    for kind in [
        ModalityArmKind::MusicTextOnly,
        ModalityArmKind::YokedMusicTextOnly,
        ModalityArmKind::AudioPlusMusicText,
    ] {
        if !by_kind.contains_key(&kind) {
            return Err("sidecar is missing a required modality arm".to_owned());
        }
    }

    let target_text = by_kind[&ModalityArmKind::MusicTextOnly];
    let yoked_text = by_kind[&ModalityArmKind::YokedMusicTextOnly];
    let audio_plus_text = by_kind[&ModalityArmKind::AudioPlusMusicText];

    let raw_audio = base_panel
        .conditions
        .iter()
        .find(|condition| condition.kind == ConditionKind::RawAudio)
        .ok_or_else(|| "validated base panel unexpectedly lacks raw_audio".to_owned())?;
    let no_evidence = base_panel
        .conditions
        .iter()
        .find(|condition| condition.kind == ConditionKind::NoEvidenceControl)
        .ok_or_else(|| "validated base panel unexpectedly lacks no_evidence_control".to_owned())?;

    if target_text.transcript_source_item_id != base_panel.item_id
        || target_text.transcript_source_work_lineage_sha256
            != base_panel.source_work_lineage_sha256
    {
        return Err(
            "music_text_only transcript must bind to the target item and source work".to_owned(),
        );
    }
    if yoked_text.transcript_source_item_id == base_panel.item_id
        || yoked_text.transcript_source_work_lineage_sha256 == base_panel.source_work_lineage_sha256
    {
        return Err(
            "yoked transcript must come from a distinct item and source-work lineage".to_owned(),
        );
    }
    if yoked_text.transcript_sha256 == target_text.transcript_sha256 {
        return Err("yoked transcript must not reuse the target transcript bytes".to_owned());
    }
    if target_text.audio_evidence_manifest_sha256.is_some()
        || yoked_text.audio_evidence_manifest_sha256.is_some()
    {
        return Err("text-only modality arms must not receive audio evidence".to_owned());
    }
    if audio_plus_text.audio_evidence_manifest_sha256.as_deref()
        != Some(base_panel.audio_evidence_manifest_sha256.as_str())
    {
        return Err(
            "audio_plus_music_text must bind the exact base-panel audio evidence".to_owned(),
        );
    }
    if audio_plus_text.transcript_sha256 != target_text.transcript_sha256
        || audio_plus_text.transcript_source_item_id != target_text.transcript_source_item_id
        || audio_plus_text.transcript_source_work_lineage_sha256
            != target_text.transcript_source_work_lineage_sha256
    {
        return Err(
            "audio-plus-text must use the exact target-item transcript from music_text_only"
                .to_owned(),
        );
    }

    if target_text.transcript_provenance_class != yoked_text.transcript_provenance_class
        || target_text.transcript_provenance_class != audio_plus_text.transcript_provenance_class
        || target_text.transcript_format != yoked_text.transcript_format
        || target_text.transcript_format != audio_plus_text.transcript_format
        || target_text.transcript_length_band_id != yoked_text.transcript_length_band_id
        || target_text.transcript_length_band_id != audio_plus_text.transcript_length_band_id
    {
        return Err(
            "target, yoked and fused transcripts must share provenance, format and length band"
                .to_owned(),
        );
    }
    if target_text
        .transcript_token_count
        .abs_diff(yoked_text.transcript_token_count)
        > sidecar.max_yoked_token_count_delta
    {
        return Err(
            "yoked transcript token count is outside the frozen matching tolerance".to_owned(),
        );
    }
    if target_text.transcript_token_count != audio_plus_text.transcript_token_count {
        return Err("audio-plus-text must use the same target transcript token count".to_owned());
    }

    for condition in sidecar.conditions.iter() {
        if !identity_matches_raw(condition, raw_audio) {
            return Err("all sidecar arms must match the base raw-audio model/runtime/prompt/adapter/decoding identities".to_owned());
        }
    }
    // Explicitly retain the base no-evidence control as the matched prior arm.
    if raw_audio.model_identity_sha256 != no_evidence.model_identity_sha256
        || raw_audio.runtime_identity_sha256 != no_evidence.runtime_identity_sha256
        || raw_audio.system_prompt_sha256 != no_evidence.system_prompt_sha256
        || raw_audio.adapter_identity_sha256 != no_evidence.adapter_identity_sha256
        || raw_audio.decoding_config_sha256 != no_evidence.decoding_config_sha256
    {
        return Err("base raw-audio and no-evidence arms are not identity matched".to_owned());
    }

    let scorable = matches!(
        base_panel.reference_disposition,
        ReferenceDisposition::Same | ReferenceDisposition::Different
    );
    let text_correct = prediction_correct(target_text.prediction, base_panel.reference_disposition);
    let yoked_correct = prediction_correct(yoked_text.prediction, base_panel.reference_disposition);
    let fusion_correct =
        prediction_correct(audio_plus_text.prediction, base_panel.reference_disposition);
    let base_correct = |kind| {
        let prediction = base_panel
            .conditions
            .iter()
            .find(|condition| condition.kind == kind)
            .map(|condition| condition.prediction)
            .ok_or_else(|| format!("base panel lacks {kind:?}"))?;
        Ok::<Option<bool>, String>(prediction_correct(
            prediction,
            base_panel.reference_disposition,
        ))
    };
    let raw_correct = base_correct(ConditionKind::RawAudio)?;
    let no_evidence_correct = base_correct(ConditionKind::NoEvidenceControl)?;
    let oracle_correct = base_correct(ConditionKind::OracleSymbolic)?;

    let mut modality_arms = vec![target_text, yoked_text, audio_plus_text]
        .into_iter()
        .map(|condition| ModalityArmOutcome {
            kind: condition.kind,
            model_identity_sha256: condition.model_identity_sha256.clone(),
            runtime_identity_sha256: condition.runtime_identity_sha256.clone(),
            system_prompt_sha256: condition.system_prompt_sha256.clone(),
            adapter_identity_sha256: condition.adapter_identity_sha256.clone(),
            decoding_config_sha256: condition.decoding_config_sha256.clone(),
            question_sha256: condition.question_sha256.clone(),
            budget_profile_sha256: condition.budget_profile_sha256.clone(),
            execution_receipt_sha256: condition.execution_receipt_sha256.clone(),
            input_context_sha256: condition.input_context_sha256.clone(),
            transcript_sha256: condition.transcript_sha256.clone(),
            transcript_source_item_id: condition.transcript_source_item_id.clone(),
            transcript_source_work_lineage_sha256: condition
                .transcript_source_work_lineage_sha256
                .clone(),
            transcript_provenance_class: condition.transcript_provenance_class,
            transcript_format: condition.transcript_format,
            transcript_token_count: condition.transcript_token_count,
            transcript_length_band_id: condition.transcript_length_band_id.clone(),
            text_evidence_manifest_sha256: condition.text_evidence_manifest_sha256.clone(),
            rights_purpose_manifest_sha256: condition.rights_purpose_manifest_sha256.clone(),
            reference_visibility_audit_sha256: condition.reference_visibility_audit_sha256.clone(),
            prediction: condition.prediction,
            prediction_correct: prediction_correct(
                condition.prediction,
                base_panel.reference_disposition,
            ),
            prediction_confidence: condition.prediction_confidence,
            audio_evidence_manifest_sha256: condition.audio_evidence_manifest_sha256.clone(),
        })
        .collect::<Vec<_>>();
    modality_arms.sort_by_key(|arm| arm.kind);

    Ok(ModalityParityReport {
        schema: "mel-hear-030-modality-parity-report-v0".to_owned(),
        sidecar_id: sidecar.sidecar_id.clone(),
        base_panel_sha256: sidecar.base_panel_sha256.clone(),
        base_panel_id: base_panel.panel_id.clone(),
        item_id: base_panel.item_id.clone(),
        target_property: base_panel.target_property,
        reference_scorable: scorable,
        base_report,
        modality_arms,
        contrasts: ModalityContrasts {
            symbolic_text_increment: correctness_delta(text_correct, no_evidence_correct),
            acoustic_increment: correctness_delta(raw_correct, no_evidence_correct),
            yoking_penalty: correctness_delta(text_correct, yoked_correct),
            fusion_increment: correctness_delta(fusion_correct, raw_correct),
            text_vs_oracle: correctness_delta(text_correct, oracle_correct),
        },
        claim_boundary: "diagnostic synthetic sidecar only; hashes bind declared identities but do not authenticate provider execution, legal rights, external visibility audits, or transcript non-leakage; text-only is symbolic reasoning, not acoustic perception; no population inference or SOTA claim".to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Sidecar {
        serde_json::from_str(include_str!(
            "../../../benchmarks/mel/registry/mel-hear-030-modality-parity-synthetic-v0.json"
        ))
        .expect("frozen modality sidecar must parse")
    }

    #[test]
    fn valid_sidecar_reuses_base_validator_and_replays_contrasts() {
        let report = audit_sidecar(&fixture()).unwrap();
        assert!(report.reference_scorable);
        assert_eq!(report.base_report.condition_count, 5);
        assert_eq!(report.modality_arms.len(), 3);
        assert_eq!(report.contrasts.symbolic_text_increment, Some(1));
        assert_eq!(report.contrasts.acoustic_increment, Some(1));
        assert_eq!(report.contrasts.yoking_penalty, Some(1));
        assert_eq!(report.contrasts.fusion_increment, Some(0));
        assert_eq!(report.contrasts.text_vs_oracle, Some(0));
    }

    #[test]
    fn report_preserves_exact_modality_input_identities() {
        let sidecar = fixture();
        let target_input = sidecar
            .conditions
            .iter()
            .find(|condition| condition.kind == ModalityArmKind::MusicTextOnly)
            .unwrap();
        let fusion_input = sidecar
            .conditions
            .iter()
            .find(|condition| condition.kind == ModalityArmKind::AudioPlusMusicText)
            .unwrap();
        let report = audit_sidecar(&sidecar).unwrap();
        let target_output = report
            .modality_arms
            .iter()
            .find(|arm| arm.kind == ModalityArmKind::MusicTextOnly)
            .unwrap();
        let fusion_output = report
            .modality_arms
            .iter()
            .find(|arm| arm.kind == ModalityArmKind::AudioPlusMusicText)
            .unwrap();

        assert_eq!(
            target_output.transcript_sha256,
            target_input.transcript_sha256
        );
        assert_eq!(
            target_output.transcript_source_work_lineage_sha256,
            target_input.transcript_source_work_lineage_sha256
        );
        assert_eq!(
            target_output.input_context_sha256,
            target_input.input_context_sha256
        );
        assert_eq!(
            target_output.rights_purpose_manifest_sha256,
            target_input.rights_purpose_manifest_sha256
        );
        assert!(target_output.audio_evidence_manifest_sha256.is_none());
        assert_eq!(
            fusion_output.audio_evidence_manifest_sha256.as_deref(),
            fusion_input.audio_evidence_manifest_sha256.as_deref()
        );
    }

    #[test]
    fn transcript_provenance_and_format_mismatch_reject() {
        let mut sidecar = fixture();
        sidecar.conditions[1].transcript_provenance_class =
            TranscriptProvenanceClass::AutomaticTranscription;
        assert!(audit_sidecar(&sidecar).is_err());

        let mut sidecar = fixture();
        sidecar.conditions[1].transcript_format = TranscriptFormat::MidiText;
        assert!(audit_sidecar(&sidecar).is_err());
    }

    #[test]
    fn base_panel_digest_mutation_rejects() {
        let mut sidecar = fixture();
        sidecar.base_panel_sha256 = "a".repeat(64);
        assert!(audit_sidecar(&sidecar).is_err());
    }

    #[test]
    fn base_panel_question_or_item_substitution_rejects() {
        let mut sidecar = fixture();
        sidecar.base_panel["question_sha256"] = Value::String("a".repeat(64));
        assert!(audit_sidecar(&sidecar).is_err());
    }

    #[test]
    fn missing_modality_arm_rejects() {
        let mut sidecar = fixture();
        sidecar.conditions.pop();
        assert!(audit_sidecar(&sidecar).is_err());
    }

    #[test]
    fn duplicate_modality_arm_rejects() {
        let mut sidecar = fixture();
        sidecar.conditions[1].kind = ModalityArmKind::MusicTextOnly;
        assert!(audit_sidecar(&sidecar).is_err());
    }

    #[test]
    fn text_only_audio_leakage_rejects() {
        let mut sidecar = fixture();
        sidecar.conditions[0].audio_evidence_manifest_sha256 = Some("a".repeat(64));
        assert!(audit_sidecar(&sidecar).is_err());
    }

    #[test]
    fn fusion_without_matching_audio_evidence_rejects() {
        let mut sidecar = fixture();
        sidecar.conditions[2].audio_evidence_manifest_sha256 = None;
        assert!(audit_sidecar(&sidecar).is_err());
    }

    #[test]
    fn wrong_item_transcript_cannot_be_marked_as_target_text() {
        let mut sidecar = fixture();
        sidecar.conditions[0].transcript_source_item_id = "donor-elsewhere".to_owned();
        assert!(audit_sidecar(&sidecar).is_err());
    }

    #[test]
    fn yoked_text_must_have_distinct_item_and_source_work() {
        let mut sidecar = fixture();
        sidecar.conditions[1].transcript_source_item_id =
            sidecar.base_panel["item_id"].as_str().unwrap().to_owned();
        assert!(audit_sidecar(&sidecar).is_err());

        let mut sidecar = fixture();
        sidecar.conditions[1].transcript_source_work_lineage_sha256 =
            sidecar.base_panel["source_work_lineage_sha256"]
                .as_str()
                .unwrap()
                .to_owned();
        assert!(audit_sidecar(&sidecar).is_err());
    }

    #[test]
    fn yoked_text_must_not_reuse_target_transcript_digest() {
        let mut sidecar = fixture();
        sidecar.conditions[1].transcript_sha256 = sidecar.conditions[0].transcript_sha256.clone();
        assert!(audit_sidecar(&sidecar).is_err());
    }

    #[test]
    fn transcript_token_length_mismatch_rejects() {
        let mut sidecar = fixture();
        sidecar.conditions[1].transcript_token_count = 400;
        assert!(audit_sidecar(&sidecar).is_err());
    }

    #[test]
    fn wrong_question_or_budget_rejects() {
        let mut sidecar = fixture();
        sidecar.conditions[0].question_sha256 = "a".repeat(64);
        assert!(audit_sidecar(&sidecar).is_err());

        let mut sidecar = fixture();
        sidecar.conditions[1].budget_profile_sha256 = "9".repeat(64);
        assert!(audit_sidecar(&sidecar).is_err());
    }

    #[test]
    fn model_or_prompt_mismatch_rejects() {
        let mut sidecar = fixture();
        sidecar.conditions[0].model_identity_sha256 = "a".repeat(64);
        assert!(audit_sidecar(&sidecar).is_err());
    }

    #[test]
    fn reference_label_exposure_or_unpermitted_rights_rejects() {
        let mut sidecar = fixture();
        sidecar.conditions[1].answer_label_exposed = true;
        assert!(audit_sidecar(&sidecar).is_err());

        let mut sidecar = fixture();
        sidecar.conditions[0].evaluation_permitted = false;
        assert!(audit_sidecar(&sidecar).is_err());
    }

    #[test]
    fn ambiguous_base_reference_has_no_binary_contrasts() {
        let mut sidecar = fixture();
        sidecar.base_panel["reference_disposition"] = Value::String("Ambiguous".to_owned());
        sidecar.base_panel_sha256 = sha256(&serde_json::to_vec(&sidecar.base_panel).unwrap());
        let report = audit_sidecar(&sidecar).unwrap();
        assert!(!report.reference_scorable);
        assert_eq!(report.contrasts.symbolic_text_increment, None);
        assert_eq!(report.contrasts.yoking_penalty, None);
    }
}
