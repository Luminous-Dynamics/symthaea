//! Composition contract joining an AS-Bench campaign outcome to an existing
//! scientific-decision proposal and evaluator resolution.
//!
//! This module does not implement the Lab API, job lifecycle, benchmark verifier,
//! scientific adjudicator, identity provider, or evidence store. Those remain with
//! #10921/#10947, #13818, and the existing decision/evidence owners. It only checks
//! that their immutable references all identify the same campaign, batch, job and
//! result artifacts.
//!
//! Digests and opaque references are integrity/linkage fields, not authentication.
//! Independent replay still requires the separately administered service identity,
//! execution isolation and authenticated receipt path described by #13818.

use super::asb_action_payload::AsBenchBatchPayloadV1;
use super::scientific_decision_replay::{
    CandidateDecisionContext, DecisionProposal, EvaluatorResolution, ExecutionStatus,
    OutcomeStatus,
};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

pub const ASB_CAMPAIGN_OUTCOME_SCHEMA_VERSION: u16 = 1;
pub const ASB_CAMPAIGN_OUTCOME_LAB_API_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AsBenchBackend {
    Replay,
    DigitalTwin,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CampaignGate {
    Discovery,
    Learning,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GateVerdict {
    Passed,
    Failed,
    NotEvaluated,
}

/// Reference to one upstream AS-Bench gate evaluation.
///
/// Metric definitions and numeric values remain in the upstream campaign evaluator.
/// This envelope binds only the exact result artifact and evaluator receipt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GateEvaluationRefV1 {
    pub gate: CampaignGate,
    pub verdict: GateVerdict,
    pub result_artifact_sha256: Option<String>,
    pub evaluator_receipt_sha256: Option<String>,
    /// Root campaign result/ledger manifest that this gate was computed from.
    pub campaign_result_manifest_sha256: Option<String>,
}

impl GateEvaluationRefV1 {
    pub fn validate(&self) -> Result<(), String> {
        match self.verdict {
            GateVerdict::Passed | GateVerdict::Failed => {
                validate_optional_digest(
                    "gate result artifact digest",
                    self.result_artifact_sha256.as_deref(),
                    true,
                )?;
                validate_optional_digest(
                    "gate evaluator receipt digest",
                    self.evaluator_receipt_sha256.as_deref(),
                    true,
                )?;
                validate_optional_digest(
                    "gate campaign result manifest digest",
                    self.campaign_result_manifest_sha256.as_deref(),
                    true,
                )?;
            }
            GateVerdict::NotEvaluated => {
                validate_optional_digest(
                    "not-evaluated gate result artifact digest",
                    self.result_artifact_sha256.as_deref(),
                    false,
                )?;
                validate_optional_digest(
                    "not-evaluated gate evaluator receipt digest",
                    self.evaluator_receipt_sha256.as_deref(),
                    false,
                )?;
                validate_optional_digest(
                    "not-evaluated campaign result manifest digest",
                    self.campaign_result_manifest_sha256.as_deref(),
                    false,
                )?;
            }
        }
        Ok(())
    }
}

/// One campaign stage's adapter-owned receipt references.
///
/// #10921/#10947 remain authoritative for interpreting the Lab API job state,
/// validating the submitted batch and proving row/measurement completeness.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AsBenchStageReceiptRefV1 {
    pub stage: u32,
    /// Digest of the exact ordered POST /v1/experiments payload.
    pub request_payload_sha256: String,
    /// Opaque reference to the canonical Lab API/job receipt owned by the adapter.
    pub lab_job_receipt_ref: String,
    /// Digest of the exact canonical Lab API/job receipt bytes.
    pub lab_job_receipt_sha256: String,
    /// Digest of the validated completed result-row manifest for this stage.
    pub result_manifest_sha256: String,
}

impl AsBenchStageReceiptRefV1 {
    fn validate(&self) -> Result<(), String> {
        if self.stage == 0 {
            return Err("AS-Bench stage numbers start at one".into());
        }
        require_nonempty("Lab API job receipt reference", &self.lab_job_receipt_ref)?;
        validate_sha256("stage request payload digest", &self.request_payload_sha256)?;
        validate_sha256("Lab API job receipt digest", &self.lab_job_receipt_sha256)?;
        validate_sha256("stage result manifest digest", &self.result_manifest_sha256)?;
        Ok(())
    }
}

/// Evaluator-side campaign summary that keeps discovery and learning independent.
///
/// The schema intentionally has no aggregate score. A campaign is a joint pass only
/// when both upstream gates independently pass. A failed or unevaluated gate cannot
/// be compensated for by a stronger result on the other gate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AsBenchCampaignOutcomeV1 {
    pub schema_version: u16,
    pub lab_api_version: u32,
    pub compatibility_manifest_sha256: String,
    pub campaign_id: String,
    pub backend: AsBenchBackend,
    pub expected_stage_count: u32,
    pub stage_receipts: Vec<AsBenchStageReceiptRefV1>,
    /// Digest of the complete campaign result/ledger manifest, not hidden truth itself.
    pub campaign_result_manifest_sha256: String,
    pub discovery_gate: GateEvaluationRefV1,
    pub learning_gate: GateEvaluationRefV1,
}

impl AsBenchCampaignOutcomeV1 {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != ASB_CAMPAIGN_OUTCOME_SCHEMA_VERSION {
            return Err("unsupported AS-Bench campaign outcome schema".into());
        }
        if self.lab_api_version != ASB_CAMPAIGN_OUTCOME_LAB_API_VERSION {
            return Err("unsupported AS-Bench Lab API version".into());
        }
        validate_sha256(
            "compatibility manifest digest",
            &self.compatibility_manifest_sha256,
        )?;
        require_nonempty("AS-Bench campaign ID", &self.campaign_id)?;
        validate_sha256(
            "campaign result manifest digest",
            &self.campaign_result_manifest_sha256,
        )?;
        if self.expected_stage_count == 0 {
            return Err("expected stage count must be positive".into());
        }
        if self.stage_receipts.len() != self.expected_stage_count as usize {
            return Err(format!(
                "campaign requires {} stage receipts, got {}",
                self.expected_stage_count,
                self.stage_receipts.len()
            ));
        }

        let mut job_refs = HashSet::with_capacity(self.stage_receipts.len());
        let mut payload_digests = HashSet::with_capacity(self.stage_receipts.len());
        for (index, receipt) in self.stage_receipts.iter().enumerate() {
            receipt.validate()?;
            let expected_stage = (index + 1) as u32;
            if receipt.stage != expected_stage {
                return Err(format!(
                    "stage receipts must be ordered and contiguous: expected {expected_stage}, got {}",
                    receipt.stage
                ));
            }
            if !job_refs.insert(receipt.lab_job_receipt_ref.as_str()) {
                return Err("duplicate Lab API job receipt reference".into());
            }
            if !payload_digests.insert(receipt.request_payload_sha256.as_str()) {
                return Err("duplicate stage request payload digest".into());
            }
        }

        if self.discovery_gate.gate != CampaignGate::Discovery {
            return Err("discovery gate reference has the wrong gate identity".into());
        }
        if self.learning_gate.gate != CampaignGate::Learning {
            return Err("learning gate reference has the wrong gate identity".into());
        }
        self.discovery_gate.validate()?;
        self.learning_gate.validate()?;
        for gate in [&self.discovery_gate, &self.learning_gate] {
            if let Some(digest) = gate.campaign_result_manifest_sha256.as_deref() {
                if digest != self.campaign_result_manifest_sha256 {
                    return Err("gate evaluation references a different campaign result manifest".into());
                }
            }
        }
        Ok(())
    }

    /// Deliberately no weighted or compensatory composite score.
    pub fn joint_pass(&self) -> bool {
        self.discovery_gate.verdict == GateVerdict::Passed
            && self.learning_gate.verdict == GateVerdict::Passed
    }

    /// Bind one submitted AS-Bench batch to the existing candidate proposal,
    /// evaluator resolution, and adapter-owned Lab API receipt.
    ///
    /// This consumes upstream validation; it does not replace the adapter's own
    /// catalog, budget, job-lifecycle, result-row or measurement checks.
    #[allow(clippy::too_many_arguments)]
    pub fn validate_stage_binding(
        &self,
        batch: &AsBenchBatchPayloadV1,
        expected_batch_size: usize,
        permitted_design_ids: &[String],
        context: &CandidateDecisionContext,
        proposal: &DecisionProposal,
        resolution: &EvaluatorResolution,
    ) -> Result<(), String> {
        self.validate()?;
        batch
            .validate(expected_batch_size, permitted_design_ids)
            .map_err(|error| format!("AS-Bench batch validation failed: {error}"))?;
        if batch.campaign_id != self.campaign_id {
            return Err("batch campaign ID differs from campaign outcome".into());
        }
        if batch.compatibility_manifest_sha256 != self.compatibility_manifest_sha256 {
            return Err("batch compatibility manifest differs from campaign outcome".into());
        }

        proposal.validate_against(context)?;
        resolution.validate_against(context, proposal)?;
        let request_digest = batch
            .payload_sha256()
            .map_err(|error| format!("compute AS-Bench request digest: {error}"))?;
        if proposal.selected_action_payload_digest != request_digest {
            return Err("proposal payload digest differs from exact AS-Bench request".into());
        }
        if resolution.recorded_action_payload_digest.as_deref() != Some(request_digest.as_str()) {
            return Err("evaluator resolution payload digest differs from exact AS-Bench request".into());
        }
        if resolution.execution_status != ExecutionStatus::Completed
            || !matches!(
                resolution.outcome_status,
                OutcomeStatus::ImmediateObserved | OutcomeStatus::DelayedObserved
            )
        {
            return Err("AS-Bench stage binding requires a completed observed job".into());
        }

        let stage = self
            .stage_receipts
            .iter()
            .find(|receipt| receipt.stage == batch.stage)
            .ok_or_else(|| "no campaign receipt exists for the submitted stage".to_string())?;
        if stage.request_payload_sha256 != request_digest {
            return Err("stage receipt does not bind the exact submitted batch".into());
        }
        if resolution.execution_receipt_ref.as_deref()
            != Some(stage.lab_job_receipt_ref.as_str())
        {
            return Err("evaluator resolution does not reference the exact Lab API job receipt".into());
        }
        let evidence_digests: HashSet<&str> = resolution
            .evaluator_evidence
            .iter()
            .map(|evidence| evidence.content_digest.as_str())
            .collect();
        if !evidence_digests.contains(stage.lab_job_receipt_sha256.as_str()) {
            return Err("evaluator evidence omits the bound Lab API job receipt digest".into());
        }
        if !evidence_digests.contains(stage.result_manifest_sha256.as_str()) {
            return Err("evaluator evidence omits the validated stage result manifest digest".into());
        }
        Ok(())
    }
}

fn validate_optional_digest(field: &str, value: Option<&str>, required: bool) -> Result<(), String> {
    match value {
        Some(digest) => validate_sha256(field, digest),
        None if required => Err(format!("{field} is required for an evaluated gate")),
        None => Ok(()),
    }
}

fn validate_sha256(field: &str, value: &str) -> Result<(), String> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(format!("{field} must be lowercase SHA-256 hex"));
    }
    Ok(())
}

fn require_nonempty(field: &str, value: &str) -> Result<(), String> {
    if value.trim().is_empty() {
        return Err(format!("{field} must not be empty"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asb_action_payload::{
        ASB_BATCH_PAYLOAD_SCHEMA_VERSION, ASB_LAB_API_VERSION,
    };
    use crate::scientific_decision_replay::{
        ActionSupport, AssignmentMechanism, CausalDesign, CostCompleteness,
        DecisionObjectiveReference, DecisionPhase, DecisionValueMode, EvidenceReference,
        PermittedActionOfferRef, PredictedOutcome, ResourceVector,
    };

    fn h(byte: char) -> String {
        std::iter::repeat_n(byte, 64).collect()
    }

    fn batch() -> AsBenchBatchPayloadV1 {
        AsBenchBatchPayloadV1 {
            schema_version: ASB_BATCH_PAYLOAD_SCHEMA_VERSION,
            lab_api_version: ASB_LAB_API_VERSION,
            compatibility_manifest_sha256: h('a'),
            campaign_id: "deepmind/nuclease-active-learning".into(),
            stage: 1,
            design_id_field: "variant_id".into(),
            design_ids: vec!["variant-1".into(), "variant-2".into()],
        }
    }

    fn gate(gate: CampaignGate, verdict: GateVerdict) -> GateEvaluationRefV1 {
        let (result_artifact_sha256, evaluator_receipt_sha256, campaign_result_manifest_sha256) = match verdict {
            GateVerdict::Passed | GateVerdict::Failed => (Some(h('c')), Some(h('d')), Some(h('f'))),
            GateVerdict::NotEvaluated => (None, None, None),
        };
        GateEvaluationRefV1 {
            gate,
            verdict,
            result_artifact_sha256,
            evaluator_receipt_sha256,
            campaign_result_manifest_sha256,
        }
    }

    fn campaign(batch: &AsBenchBatchPayloadV1) -> AsBenchCampaignOutcomeV1 {
        AsBenchCampaignOutcomeV1 {
            schema_version: ASB_CAMPAIGN_OUTCOME_SCHEMA_VERSION,
            lab_api_version: ASB_CAMPAIGN_OUTCOME_LAB_API_VERSION,
            compatibility_manifest_sha256: h('a'),
            campaign_id: batch.campaign_id.clone(),
            backend: AsBenchBackend::Replay,
            expected_stage_count: 1,
            stage_receipts: vec![AsBenchStageReceiptRefV1 {
                stage: 1,
                request_payload_sha256: batch.payload_sha256().unwrap(),
                lab_job_receipt_ref: "asb-lab-job:job-1".into(),
                lab_job_receipt_sha256: h('b'),
                result_manifest_sha256: h('e'),
            }],
            campaign_result_manifest_sha256: h('f'),
            discovery_gate: gate(CampaignGate::Discovery, GateVerdict::Passed),
            learning_gate: gate(CampaignGate::Learning, GateVerdict::Passed),
        }
    }

    fn decision_triplet(
        batch: &AsBenchBatchPayloadV1,
    ) -> (CandidateDecisionContext, DecisionProposal, EvaluatorResolution) {
        let payload_digest = batch.payload_sha256().unwrap();
        let mut context = CandidateDecisionContext {
            schema_version: 1,
            episode_id: "asb-nuclease-stage-1".into(),
            parent_episode_id: None,
            task_family_id: "asb-biology-nuclease".into(),
            decision_index: 1,
            decision_time_ms: 1,
            deadline_ms: Some(100),
            phase: DecisionPhase::ExperimentalDesign,
            decision_objective: DecisionObjectiveReference {
                objective_digest: h('1'),
                mode: DecisionValueMode::NotQuantified,
                utility_unit: None,
                loss_table_digest: None,
            },
            research_state_sha256: h('2'),
            evidence_prefix_sha256: h('3'),
            permitted_action_offer_list_sha256: String::new(),
            context_digest: String::new(),
            evidence_available_at_decision: Vec::new(),
            permitted_action_offers: vec![PermittedActionOfferRef {
                offer_id: "offer-1".into(),
                action_payload_sha256: payload_digest.clone(),
            }],
            estimated_budget: ResourceVector::default(),
        };
        context.permitted_action_offer_list_sha256 =
            context.canonical_permitted_offer_list_sha256().unwrap();
        context.context_digest = context.canonical_context_sha256().unwrap();

        let proposal = DecisionProposal {
            episode_id: context.episode_id.clone(),
            policy_id: "symthaea-policy".into(),
            policy_version: "test-v1".into(),
            selected_action_id: "offer-1".into(),
            selected_action_payload_digest: payload_digest.clone(),
            rationale_digest: h('4'),
            assumption_digests: Vec::new(),
            predicted_outcomes: vec![PredictedOutcome {
                outcome_label: "batch_completed".into(),
                probability_micros: 1_000_000,
            }],
            assignment_mechanism: AssignmentMechanism::Deterministic {
                policy_digest: h('5'),
            },
            causal_design: CausalDesign::NotClaimed,
            identification_assumption_digests: Vec::new(),
        };

        let resolution = EvaluatorResolution {
            episode_id: context.episode_id.clone(),
            execution_status: ExecutionStatus::Completed,
            outcome_status: OutcomeStatus::ImmediateObserved,
            action_support: ActionSupport::RecordedAction,
            recorded_action_id: Some("offer-1".into()),
            recorded_action_payload_digest: Some(payload_digest),
            execution_receipt_ref: Some("asb-lab-job:job-1".into()),
            outcome_label: Some("batch_completed".into()),
            evaluator_evidence: vec![
                EvidenceReference {
                    evidence_id: "asb-job-receipt".into(),
                    content_digest: h('b'),
                    observed_at_ms: 2,
                    available_at_ms: 2,
                },
                EvidenceReference {
                    evidence_id: "asb-stage-results".into(),
                    content_digest: h('e'),
                    observed_at_ms: 2,
                    available_at_ms: 2,
                },
            ],
            finalized_at_ms: Some(3),
            actual_cost: ResourceVector::default(),
            cost_completeness: CostCompleteness::Partial,
            independent_adjudication_ref: None,
        };
        (context, proposal, resolution)
    }

    #[test]
    fn discovery_and_learning_are_independent_non_compensatory_gates() {
        let mut value = campaign(&batch());
        value.discovery_gate.verdict = GateVerdict::Passed;
        value.learning_gate.verdict = GateVerdict::Failed;
        assert!(value.validate().is_ok());
        assert!(!value.joint_pass());
    }

    #[test]
    fn both_gates_must_pass_for_joint_campaign_pass() {
        let value = campaign(&batch());
        assert!(value.validate().is_ok());
        assert!(value.joint_pass());
    }

    #[test]
    fn not_evaluated_gate_cannot_carry_a_pass_like_receipt() {
        let mut value = campaign(&batch());
        value.discovery_gate = GateEvaluationRefV1 {
            gate: CampaignGate::Discovery,
            verdict: GateVerdict::NotEvaluated,
            result_artifact_sha256: Some(h('c')),
            evaluator_receipt_sha256: None,
            campaign_result_manifest_sha256: None,
        };
        assert!(value.validate().is_err());
        assert!(!value.joint_pass());
    }

    #[test]
    fn gate_evaluation_must_bind_the_exact_campaign_result_manifest() {
        let mut value = campaign(&batch());
        value.learning_gate.campaign_result_manifest_sha256 = Some(h('9'));
        assert!(value.validate().is_err());
    }

    #[test]
    fn campaign_requires_every_stage_in_exact_order() {
        let mut value = campaign(&batch());
        value.expected_stage_count = 2;
        assert!(value.validate().is_err());
        value.expected_stage_count = 1;
        value.stage_receipts[0].stage = 2;
        assert!(value.validate().is_err());
    }

    #[test]
    fn campaign_rejects_duplicate_job_receipts_and_duplicate_payloads() {
        let batch = batch();
        let mut value = campaign(&batch);
        value.expected_stage_count = 2;
        let mut second = value.stage_receipts[0].clone();
        second.stage = 2;
        second.lab_job_receipt_ref = "asb-lab-job:job-2".into();
        value.stage_receipts.push(second.clone());
        assert!(value.validate().is_err());
        value.stage_receipts[1].request_payload_sha256 = h('9');
        value.stage_receipts[1].lab_job_receipt_ref =
            value.stage_receipts[0].lab_job_receipt_ref.clone();
        assert!(value.validate().is_err());
    }

    #[test]
    fn binds_exact_batch_proposal_job_and_result_artifacts() {
        let batch = batch();
        let value = campaign(&batch);
        let (context, proposal, resolution) = decision_triplet(&batch);
        let permitted = vec!["variant-1".into(), "variant-2".into()];
        assert!(value
            .validate_stage_binding(
                &batch,
                2,
                &permitted,
                &context,
                &proposal,
                &resolution
            )
            .is_ok());
    }

    #[test]
    fn rejects_job_receipt_substitution_even_when_action_payload_matches() {
        let batch = batch();
        let value = campaign(&batch);
        let (context, proposal, mut resolution) = decision_triplet(&batch);
        resolution.execution_receipt_ref = Some("asb-lab-job:substituted".into());
        let permitted = vec!["variant-1".into(), "variant-2".into()];
        assert!(value
            .validate_stage_binding(
                &batch,
                2,
                &permitted,
                &context,
                &proposal,
                &resolution
            )
            .is_err());
    }

    #[test]
    fn rejects_batch_order_change_after_proposal() {
        let batch = batch();
        let value = campaign(&batch);
        let (context, proposal, resolution) = decision_triplet(&batch);
        let mut reordered = batch.clone();
        reordered.design_ids.reverse();
        let permitted = vec!["variant-1".into(), "variant-2".into()];
        assert!(value
            .validate_stage_binding(
                &reordered,
                2,
                &permitted,
                &context,
                &proposal,
                &resolution
            )
            .is_err());
    }

    #[test]
    fn rejects_unobserved_job_for_completed_campaign_stage() {
        let batch = batch();
        let value = campaign(&batch);
        let (context, proposal, mut resolution) = decision_triplet(&batch);
        resolution.outcome_status = OutcomeStatus::AwaitingObservation;
        resolution.outcome_label = None;
        resolution.finalized_at_ms = None;
        let permitted = vec!["variant-1".into(), "variant-2".into()];
        assert!(value
            .validate_stage_binding(
                &batch,
                2,
                &permitted,
                &context,
                &proposal,
                &resolution
            )
            .is_err());
    }
}
