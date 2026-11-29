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
    CandidateDecisionContext, CostCompleteness, DecisionProposal, EvaluatorResolution,
    ExecutionStatus, OutcomeStatus,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashSet};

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
pub enum CampaignLifecycleStatus {
    NotStarted,
    InProgress,
    AwaitingAdjudication,
    Completed,
    Failed,
    TimedOut,
    Aborted,
    Stopped,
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

/// Lifecycle outcome for one candidate or Lab API attempt. Failed, rejected, timed-out,
/// pending and not-submitted attempts remain first-class denominator entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AsBenchAttemptDisposition {
    NotSubmitted,
    RejectedBeforeSubmission,
    RejectedByLab,
    Queued,
    Running,
    Completed,
    Failed,
    TimedOut,
    Aborted,
}

/// One attempt entry from the adapter-owned append-only campaign ledger.
///
/// This envelope records references only; #10921/#10947 remain authoritative for the
/// underlying request/response and job lifecycle semantics. Every attempt carries a
/// cost-accounting receipt, even when its completeness is Partial or Unknown.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AsBenchAttemptReceiptRefV1 {
    pub attempt_id: String,
    pub stage: u32,
    /// One-based, contiguous attempt ordinal within this stage.
    pub attempt_index: u32,
    pub request_payload_sha256: String,
    pub disposition: AsBenchAttemptDisposition,
    /// Canonical Lab job ID from the adapter ledger. Replayed/idempotent requests
    /// may legitimately share this identity while retaining distinct attempt IDs.
    pub lab_job_id: Option<String>,
    pub lab_job_receipt_ref: Option<String>,
    pub lab_job_receipt_sha256: Option<String>,
    pub result_manifest_sha256: Option<String>,
    pub cost_receipt_ref: String,
    pub cost_receipt_sha256: String,
    pub cost_completeness: CostCompleteness,
    pub terminal_reason: Option<String>,
}

impl AsBenchAttemptReceiptRefV1 {
    fn validate(&self) -> Result<(), String> {
        require_nonempty("attempt ID", &self.attempt_id)?;
        if self.stage == 0 || self.attempt_index == 0 {
            return Err("attempt stage and index must be one-based".into());
        }
        validate_sha256("attempt request payload digest", &self.request_payload_sha256)?;
        require_nonempty("attempt cost receipt reference", &self.cost_receipt_ref)?;
        validate_sha256("attempt cost receipt digest", &self.cost_receipt_sha256)?;
        match self.disposition {
            AsBenchAttemptDisposition::NotSubmitted
            | AsBenchAttemptDisposition::RejectedBeforeSubmission => {
                if self.lab_job_id.is_some()
                    || self.lab_job_receipt_ref.is_some()
                    || self.lab_job_receipt_sha256.is_some()
                    || self.result_manifest_sha256.is_some()
                {
                    return Err("pre-submission attempt cannot carry Lab job or result receipts".into());
                }
                require_nonempty(
                    "pre-submission terminal reason",
                    self.terminal_reason.as_deref().unwrap_or_default(),
                )?;
            }
            AsBenchAttemptDisposition::RejectedByLab => {
                require_nonempty(
                    "Lab API rejection receipt reference",
                    self.lab_job_receipt_ref.as_deref().unwrap_or_default(),
                )?;
                validate_sha256(
                    "Lab API rejection receipt digest",
                    self.lab_job_receipt_sha256.as_deref().unwrap_or_default(),
                )?;
                if self.lab_job_id.is_some() || self.result_manifest_sha256.is_some() {
                    return Err("Lab-rejected attempt cannot carry an accepted job ID or result manifest".into());
                }
                require_nonempty(
                    "Lab rejection reason",
                    self.terminal_reason.as_deref().unwrap_or_default(),
                )?;
            }
            AsBenchAttemptDisposition::Queued | AsBenchAttemptDisposition::Running => {
                require_nonempty("accepted Lab job ID", self.lab_job_id.as_deref().unwrap_or_default())?;
                require_nonempty(
                    "accepted Lab job receipt reference",
                    self.lab_job_receipt_ref.as_deref().unwrap_or_default(),
                )?;
                validate_sha256(
                    "accepted Lab job receipt digest",
                    self.lab_job_receipt_sha256.as_deref().unwrap_or_default(),
                )?;
                if self.result_manifest_sha256.is_some() || self.terminal_reason.is_some() {
                    return Err("pending job cannot carry a result manifest or terminal reason".into());
                }
            }
            AsBenchAttemptDisposition::Completed => {
                require_nonempty("completed Lab job ID", self.lab_job_id.as_deref().unwrap_or_default())?;
                require_nonempty(
                    "completed Lab job receipt reference",
                    self.lab_job_receipt_ref.as_deref().unwrap_or_default(),
                )?;
                validate_sha256(
                    "completed Lab job receipt digest",
                    self.lab_job_receipt_sha256.as_deref().unwrap_or_default(),
                )?;
                validate_sha256(
                    "completed attempt result manifest digest",
                    self.result_manifest_sha256.as_deref().unwrap_or_default(),
                )?;
                if self.terminal_reason.is_some() {
                    return Err("completed attempt cannot carry a failure reason".into());
                }
            }
            AsBenchAttemptDisposition::Failed => {
                require_nonempty("failed Lab job ID", self.lab_job_id.as_deref().unwrap_or_default())?;
                require_nonempty(
                    "failed Lab job receipt reference",
                    self.lab_job_receipt_ref.as_deref().unwrap_or_default(),
                )?;
                validate_sha256(
                    "failed Lab job receipt digest",
                    self.lab_job_receipt_sha256.as_deref().unwrap_or_default(),
                )?;
                if self.result_manifest_sha256.is_some() {
                    return Err("failed attempt cannot carry a completed result manifest".into());
                }
                require_nonempty(
                    "failed attempt terminal reason",
                    self.terminal_reason.as_deref().unwrap_or_default(),
                )?;
            }
            AsBenchAttemptDisposition::TimedOut | AsBenchAttemptDisposition::Aborted => {
                require_nonempty(
                    "timeout/abort terminal reason",
                    self.terminal_reason.as_deref().unwrap_or_default(),
                )?;
                if self.result_manifest_sha256.is_some() {
                    return Err("timeout/aborted attempt cannot carry a completed result manifest".into());
                }
                match (
                    self.lab_job_id.as_deref(),
                    self.lab_job_receipt_ref.as_deref(),
                    self.lab_job_receipt_sha256.as_deref(),
                ) {
                    (None, None, None) => {}
                    (Some(job_id), Some(receipt_ref), Some(digest)) => {
                        require_nonempty("last observed Lab job ID", job_id)?;
                        require_nonempty("last observed Lab receipt reference", receipt_ref)?;
                        validate_sha256("last observed Lab receipt digest", digest)?;
                    }
                    _ => return Err("timeout/abort requires job ID, Lab receipt reference and digest together, or none".into()),
                }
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
    /// Attempt from the complete attempt ledger that supplied this stage's accepted result.
    pub attempt_id: String,
    /// Canonical accepted Lab job identity, stable across idempotent replay submissions.
    pub lab_job_id: String,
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
        require_nonempty("stage attempt ID", &self.attempt_id)?;
        require_nonempty("stage Lab job ID", &self.lab_job_id)?;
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
    /// Projection of the adapter-owned AttemptLedgerV1 lifecycle state.
    pub lifecycle_status: CampaignLifecycleStatus,
    /// Required for NotStarted and terminal failure/stop outcomes.
    pub terminal_reason: Option<String>,
    /// Attempt records may be empty only for a campaign explicitly marked NotStarted.
    /// Complete ordered attempt list, including pre-submission rejects, API rejects,
    /// pending jobs, failures, timeouts, aborted runs and successful runs.
    pub attempt_receipts: Vec<AsBenchAttemptReceiptRefV1>,
    /// Canonical SHA-256 emitted by the adapter over its complete AttemptLedgerV1,
    /// including cost receipts and the full job metadata. This composition layer
    /// treats it as opaque and never re-hashes its smaller receipt projection.
    pub attempt_ledger_sha256: String,
    /// Adapter-owned append-only ledger receipt; independent validation must reconcile
    /// it against the authoritative Lab API ledger rather than trusting this field alone.
    pub attempt_ledger_receipt_ref: String,
    pub attempt_ledger_receipt_sha256: String,
    /// Values parsed from the adapter receipt itself; the verifier must recompute the
    /// receipt digest and authenticate its producer before treating these as authoritative.
    pub attempt_ledger_receipt_campaign_id: String,
    pub attempt_ledger_receipt_manifest_sha256: String,
    pub attempt_ledger_receipt_ledger_sha256: String,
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
        if self.stage_receipts.len() > self.expected_stage_count as usize {
            return Err("campaign has more stage receipts than declared stages".into());
        }
        require_nonempty("attempt ledger receipt reference", &self.attempt_ledger_receipt_ref)?;
        validate_sha256(
            "attempt ledger receipt digest",
            &self.attempt_ledger_receipt_sha256,
        )?;
        require_nonempty(
            "attempt ledger receipt campaign ID",
            &self.attempt_ledger_receipt_campaign_id,
        )?;
        if self.attempt_ledger_receipt_campaign_id != self.campaign_id {
            return Err("attempt ledger receipt is bound to a different campaign".into());
        }
        validate_sha256(
            "attempt ledger receipt compatibility manifest digest",
            &self.attempt_ledger_receipt_manifest_sha256,
        )?;
        if self.attempt_ledger_receipt_manifest_sha256 != self.compatibility_manifest_sha256 {
            return Err("attempt ledger receipt is bound to a different compatibility manifest".into());
        }
        validate_sha256("attempt ledger digest", &self.attempt_ledger_sha256)?;
        validate_sha256(
            "attempt ledger receipt's ledger digest",
            &self.attempt_ledger_receipt_ledger_sha256,
        )?;
        if self.attempt_ledger_receipt_ledger_sha256 != self.attempt_ledger_sha256 {
            return Err("attempt ledger receipt does not bind the exact canonical attempt ledger".into());
        }
        if self.attempt_receipts.is_empty()
            && self.lifecycle_status != CampaignLifecycleStatus::NotStarted
        {
            return Err("only a NotStarted campaign may have an empty attempt ledger".into());
        }
        if !self.attempt_receipts.is_empty()
            && self.lifecycle_status == CampaignLifecycleStatus::NotStarted
        {
            return Err("NotStarted campaign cannot contain attempts".into());
        }
        match self.lifecycle_status {
            CampaignLifecycleStatus::NotStarted => {
                require_nonempty(
                    "not-started campaign reason",
                    self.terminal_reason.as_deref().unwrap_or_default(),
                )?;
                if !matches!(self.discovery_gate.verdict, GateVerdict::NotEvaluated)
                    || !matches!(self.learning_gate.verdict, GateVerdict::NotEvaluated)
                {
                    return Err("NotStarted campaign cannot have evaluated gates".into());
                }
            }
            CampaignLifecycleStatus::InProgress
            | CampaignLifecycleStatus::AwaitingAdjudication
            | CampaignLifecycleStatus::Completed => {
                if self.terminal_reason.is_some() {
                    return Err("non-terminal campaign state cannot carry a terminal reason".into());
                }
            }
            CampaignLifecycleStatus::Failed
            | CampaignLifecycleStatus::TimedOut
            | CampaignLifecycleStatus::Aborted
            | CampaignLifecycleStatus::Stopped => {
                if self.attempt_receipts.is_empty() {
                    return Err("terminal failure/stop campaign requires an attempt record".into());
                }
                require_nonempty(
                    "terminal campaign reason",
                    self.terminal_reason.as_deref().unwrap_or_default(),
                )?;
            }
        }

        let mut attempt_ids = HashSet::with_capacity(self.attempt_receipts.len());
        let mut cost_receipt_refs = HashSet::with_capacity(self.attempt_receipts.len());
        let mut next_index_by_stage = BTreeMap::<u32, u32>::new();
        let mut last_stage = 0_u32;
        for attempt in &self.attempt_receipts {
            attempt.validate()?;
            if attempt.stage > self.expected_stage_count {
                return Err("attempt references a stage outside this campaign".into());
            }
            if attempt.stage < last_stage {
                return Err("attempt ledger must be ordered by stage then attempt index".into());
            }
            last_stage = attempt.stage;
            if !attempt_ids.insert(attempt.attempt_id.as_str()) {
                return Err("duplicate attempt ID in campaign ledger".into());
            }
            if !cost_receipt_refs.insert(attempt.cost_receipt_ref.as_str()) {
                return Err("each attempt must have a unique cost receipt reference".into());
            }
            let expected_index = next_index_by_stage
                .get(&attempt.stage)
                .copied()
                .unwrap_or(0)
                .checked_add(1)
                .ok_or_else(|| "attempt index overflow".to_string())?;
            if attempt.attempt_index != expected_index {
                return Err(format!(
                    "attempt indexes must be contiguous within stage {}: expected {}, got {}",
                    attempt.stage, expected_index, attempt.attempt_index
                ));
            }
            next_index_by_stage.insert(attempt.stage, expected_index);
        }

        let mut job_refs = HashSet::with_capacity(self.stage_receipts.len());
        let mut job_ids_by_stage = HashSet::with_capacity(self.stage_receipts.len());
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
            if !job_ids_by_stage.insert((receipt.stage, receipt.lab_job_id.as_str())) {
                return Err("duplicate stage job summary".into());
            }
            if !payload_digests.insert(receipt.request_payload_sha256.as_str()) {
                return Err("duplicate stage request payload digest".into());
            }
            let matching_attempt = self
                .attempt_receipts
                .iter()
                .find(|attempt| attempt.attempt_id == receipt.attempt_id)
                .ok_or_else(|| "stage receipt does not reference an attempt in the campaign ledger".to_string())?;
            if matching_attempt.stage != receipt.stage
                || matching_attempt.disposition != AsBenchAttemptDisposition::Completed
                || matching_attempt.lab_job_id.as_deref() != Some(receipt.lab_job_id.as_str())
                || matching_attempt.request_payload_sha256 != receipt.request_payload_sha256
                || matching_attempt.lab_job_receipt_ref.as_deref()
                    != Some(receipt.lab_job_receipt_ref.as_str())
                || matching_attempt.lab_job_receipt_sha256.as_deref()
                    != Some(receipt.lab_job_receipt_sha256.as_str())
                || matching_attempt.result_manifest_sha256.as_deref()
                    != Some(receipt.result_manifest_sha256.as_str())
            {
                return Err("stage receipt does not match its completed attempt-ledger entry".into());
            }
            let completed_job_ids: BTreeSet<&str> = self
                .attempt_receipts
                .iter()
                .filter(|attempt| {
                    attempt.stage == receipt.stage
                        && attempt.disposition == AsBenchAttemptDisposition::Completed
                })
                .filter_map(|attempt| attempt.lab_job_id.as_deref())
                .collect();
            if completed_job_ids.len() != 1
                || !completed_job_ids.contains(receipt.lab_job_id.as_str())
            {
                return Err("each stage must resolve to exactly one distinct completed Lab job".into());
            }
            let attempts_for_job: Vec<&AsBenchAttemptReceiptRefV1> = self
                .attempt_receipts
                .iter()
                .filter(|attempt| {
                    attempt.stage == receipt.stage
                        && attempt.disposition == AsBenchAttemptDisposition::Completed
                        && attempt.lab_job_id.as_deref() == Some(receipt.lab_job_id.as_str())
                })
                .collect();
            if attempts_for_job.iter().any(|attempt| {
                attempt.request_payload_sha256 != receipt.request_payload_sha256
                    || attempt.result_manifest_sha256.as_deref()
                        != Some(receipt.result_manifest_sha256.as_str())
            }) {
                return Err("idempotent attempts for one completed Lab job disagree on payload or result manifest".into());
            }
        }

        let expected_stage_ids: BTreeSet<u32> = (1..=self.expected_stage_count).collect();
        let completed_attempt_stage_ids: BTreeSet<u32> = self
            .attempt_receipts
            .iter()
            .filter(|attempt| attempt.disposition == AsBenchAttemptDisposition::Completed)
            .map(|attempt| attempt.stage)
            .collect();
        let all_attempt_stages_completed = completed_attempt_stage_ids == expected_stage_ids;
        let all_stages_completed = self.stage_receipts.len() == self.expected_stage_count as usize
            && self.stage_receipts.iter().enumerate().all(|(index, receipt)| {
                receipt.stage == (index + 1) as u32
            });
        match self.lifecycle_status {
            CampaignLifecycleStatus::NotStarted => {
                if !self.stage_receipts.is_empty() {
                    return Err("NotStarted campaign cannot have stage receipts".into());
                }
            }
            CampaignLifecycleStatus::InProgress => {
                if all_stages_completed || all_attempt_stages_completed {
                    return Err("all stages are complete; campaign must await adjudication".into());
                }
            }
            CampaignLifecycleStatus::AwaitingAdjudication => {
                if !all_stages_completed {
                    return Err("AwaitingAdjudication requires all campaign stages to be complete".into());
                }
            }
            CampaignLifecycleStatus::Completed => {
                if !all_stages_completed
                    || self.discovery_gate.verdict == GateVerdict::NotEvaluated
                    || self.learning_gate.verdict == GateVerdict::NotEvaluated
                {
                    return Err("Completed campaign requires every stage and both gate evaluations".into());
                }
            }
            CampaignLifecycleStatus::Failed
            | CampaignLifecycleStatus::TimedOut
            | CampaignLifecycleStatus::Aborted
            | CampaignLifecycleStatus::Stopped => {}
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
        self.lifecycle_status == CampaignLifecycleStatus::Completed
            && self.discovery_gate.verdict == GateVerdict::Passed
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
        let attempt = self
            .attempt_receipts
            .iter()
            .find(|attempt| attempt.attempt_id == stage.attempt_id)
            .ok_or_else(|| "stage attempt is absent from the campaign attempt ledger".to_string())?;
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
        if !evidence_digests.contains(attempt.cost_receipt_sha256.as_str()) {
            return Err("evaluator evidence omits the attempt cost receipt digest".into());
        }
        if !evidence_digests.contains(self.attempt_ledger_receipt_sha256.as_str()) {
            return Err("evaluator evidence omits the complete attempt-ledger receipt digest".into());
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
        let attempt = AsBenchAttemptReceiptRefV1 {
            attempt_id: "attempt-stage-1-1".into(),
            stage: 1,
            attempt_index: 1,
            request_payload_sha256: batch.payload_sha256().unwrap(),
            disposition: AsBenchAttemptDisposition::Completed,
            lab_job_id: Some("job-1".into()),
            lab_job_receipt_ref: Some("asb-lab-job:job-1".into()),
            lab_job_receipt_sha256: Some(h('b')),
            result_manifest_sha256: Some(h('e')),
            cost_receipt_ref: "cost:attempt-stage-1-1".into(),
            cost_receipt_sha256: h('8'),
            cost_completeness: CostCompleteness::Partial,
            terminal_reason: None,
        };
        AsBenchCampaignOutcomeV1 {
            schema_version: ASB_CAMPAIGN_OUTCOME_SCHEMA_VERSION,
            lab_api_version: ASB_CAMPAIGN_OUTCOME_LAB_API_VERSION,
            compatibility_manifest_sha256: h('a'),
            campaign_id: batch.campaign_id.clone(),
            backend: AsBenchBackend::Replay,
            expected_stage_count: 1,
            lifecycle_status: CampaignLifecycleStatus::Completed,
            terminal_reason: None,
            attempt_receipts: vec![attempt],
            attempt_ledger_sha256: h('7'),
            attempt_ledger_receipt_ref: "attempt-ledger:campaign-1".into(),
            attempt_ledger_receipt_sha256: h('9'),
            attempt_ledger_receipt_campaign_id: batch.campaign_id.clone(),
            attempt_ledger_receipt_manifest_sha256: h('a'),
            attempt_ledger_receipt_ledger_sha256: h('7'),
            stage_receipts: vec![AsBenchStageReceiptRefV1 {
                stage: 1,
                attempt_id: "attempt-stage-1-1".into(),
                lab_job_id: "job-1".into(),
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
                EvidenceReference {
                    evidence_id: "asb-attempt-cost".into(),
                    content_digest: h('8'),
                    observed_at_ms: 2,
                    available_at_ms: 2,
                },
                EvidenceReference {
                    evidence_id: "asb-attempt-ledger".into(),
                    content_digest: h('9'),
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
    fn failed_attempts_remain_in_the_campaign_denominator_before_success() {
        let batch = batch();
        let mut value = campaign(&batch);
        let failed = AsBenchAttemptReceiptRefV1 {
            attempt_id: "attempt-stage-1-1-failed".into(),
            stage: 1,
            attempt_index: 1,
            request_payload_sha256: batch.payload_sha256().unwrap(),
            disposition: AsBenchAttemptDisposition::Failed,
            lab_job_id: Some("job-failed-1".into()),
            lab_job_receipt_ref: Some("asb-lab-job:failed-1".into()),
            lab_job_receipt_sha256: Some(h('6')),
            result_manifest_sha256: None,
            cost_receipt_ref: "cost:failed-1".into(),
            cost_receipt_sha256: h('7'),
            cost_completeness: CostCompleteness::Complete,
            terminal_reason: Some("worker exited before complete result batch".into()),
        };
        let mut completed = value.attempt_receipts[0].clone();
        completed.attempt_id = "attempt-stage-1-2-completed".into();
        completed.attempt_index = 2;
        value.attempt_receipts = vec![failed, completed];
        value.stage_receipts[0].attempt_id = "attempt-stage-1-2-completed".into();
        assert!(value.validate().is_ok());
        assert_eq!(value.attempt_receipts.len(), 2);
        assert_eq!(
            value.attempt_receipts[0].disposition,
            AsBenchAttemptDisposition::Failed
        );
    }

    #[test]
    fn adapter_receipt_must_bind_the_exact_campaign_attempt_ledger() {
        let batch = batch();
        let mut value = campaign(&batch);
        value.attempt_ledger_receipt_ledger_sha256 = h('7');
        assert!(value.validate().is_err());
    }

    #[test]
    fn adapter_receipt_must_bind_the_exact_campaign_and_manifest() {
        let batch = batch();
        let mut value = campaign(&batch);
        value.attempt_ledger_receipt_campaign_id = "different-campaign".into();
        assert!(value.validate().is_err());
        value = campaign(&batch);
        value.attempt_ledger_receipt_manifest_sha256 = h('7');
        assert!(value.validate().is_err());
    }

    #[test]
    fn adapter_attempt_ledger_digest_is_opaque_but_receipt_bound() {
        let batch = batch();
        let mut value = campaign(&batch);
        value.attempt_ledger_receipt_ledger_sha256 = h('6');
        assert!(value.validate().is_err());
    }

    #[test]
    fn timeout_before_lab_submission_remains_a_valid_attempt() {
        let batch = batch();
        let mut value = campaign(&batch);
        value.attempt_receipts[0].disposition = AsBenchAttemptDisposition::TimedOut;
        value.attempt_receipts[0].lab_job_receipt_ref = None;
        value.attempt_receipts[0].lab_job_receipt_sha256 = None;
        value.attempt_receipts[0].result_manifest_sha256 = None;
        value.attempt_receipts[0].terminal_reason = Some("submission deadline elapsed".into());
        assert!(value.attempt_receipts[0].validate().is_ok());
        assert!(value.validate().is_err());
        // The stage receipt still claims a completed measurement from this attempt,
        // so the campaign-level stage join must reject it even though the attempt
        // shape itself is valid as a pre-submission timeout.
    }

    #[test]
    fn timeout_after_lab_acceptance_retains_the_receipt_without_results() {
        let batch = batch();
        let mut value = campaign(&batch);
        value.attempt_receipts[0].disposition = AsBenchAttemptDisposition::TimedOut;
        value.attempt_receipts[0].result_manifest_sha256 = None;
        value.attempt_receipts[0].terminal_reason = Some("client polling deadline elapsed".into());
        assert!(value.attempt_receipts[0].validate().is_ok());
        assert!(value.validate().is_err());
        // As above, a campaign stage cannot be promoted from a timed-out attempt.
    }

    #[test]
    fn attempt_ordinals_must_be_contiguous_and_stage_ordered() {
        let batch = batch();
        let mut value = campaign(&batch);
        let mut second = value.attempt_receipts[0].clone();
        second.attempt_id = "attempt-3".into();
        second.attempt_index = 3;
        second.disposition = AsBenchAttemptDisposition::Failed;
        second.lab_job_receipt_ref = Some("asb-lab-job:failed-3".into());
        second.lab_job_receipt_sha256 = Some(h('6'));
        second.result_manifest_sha256 = None;
        second.cost_receipt_ref = "cost:attempt-3".into();
        second.cost_receipt_sha256 = h('7');
        second.terminal_reason = Some("retry failed".into());
        value.attempt_receipts.push(second);
        assert!(value.validate().is_err());
    }

    #[test]
    fn every_attempt_requires_an_explicit_cost_receipt_even_when_unknown() {
        let batch = batch();
        let mut value = campaign(&batch);
        value.attempt_receipts[0].cost_completeness = CostCompleteness::Unknown;
        value.attempt_receipts[0].cost_receipt_ref.clear();
        assert!(value.validate().is_err());
    }

    #[test]
    fn stage_receipt_must_reference_the_completed_attempt_not_a_failed_retry() {
        let batch = batch();
        let mut value = campaign(&batch);
        let failed = AsBenchAttemptReceiptRefV1 {
            attempt_id: "attempt-failed".into(),
            stage: 1,
            attempt_index: 1,
            request_payload_sha256: batch.payload_sha256().unwrap(),
            disposition: AsBenchAttemptDisposition::Failed,
            lab_job_id: Some("job-failed".into()),
            lab_job_receipt_ref: Some("asb-job:failed".into()),
            lab_job_receipt_sha256: Some(h('6')),
            result_manifest_sha256: None,
            cost_receipt_ref: "cost:failed".into(),
            cost_receipt_sha256: h('7'),
            cost_completeness: CostCompleteness::Partial,
            terminal_reason: Some("execution failed".into()),
        };
        value.attempt_receipts.insert(0, failed);
        value.attempt_receipts[1].attempt_index = 2;
        value.stage_receipts[0].attempt_id = "attempt-failed".into();
        assert!(value.validate().is_err());
    }

    #[test]
    fn not_started_campaign_is_a_valid_denominator_entry_without_attempts() {
        let mut value = campaign(&batch());
        value.lifecycle_status = CampaignLifecycleStatus::NotStarted;
        value.terminal_reason = Some("eligible campaign was not dispatched".into());
        value.attempt_receipts.clear();
        value.stage_receipts.clear();
        value.attempt_ledger_sha256 = h('7');
        value.attempt_ledger_receipt_ledger_sha256 = h('7');
        value.discovery_gate = gate(CampaignGate::Discovery, GateVerdict::NotEvaluated);
        value.learning_gate = gate(CampaignGate::Learning, GateVerdict::NotEvaluated);
        assert!(value.validate().is_ok());
        assert!(!value.joint_pass());
    }

    #[test]
    fn failed_campaign_with_partial_stage_prefix_remains_representable() {
        let batch = batch();
        let mut value = campaign(&batch);
        value.lifecycle_status = CampaignLifecycleStatus::Failed;
        value.terminal_reason = Some("worker failed during stage two".into());
        value.expected_stage_count = 2;
        value.stage_receipts.clear();
        value.attempt_receipts[0].disposition = AsBenchAttemptDisposition::Failed;
        value.attempt_receipts[0].result_manifest_sha256 = None;
        value.attempt_receipts[0].terminal_reason = Some("worker failed".into());
        value.discovery_gate = gate(CampaignGate::Discovery, GateVerdict::NotEvaluated);
        value.learning_gate = gate(CampaignGate::Learning, GateVerdict::NotEvaluated);
        assert!(value.validate().is_ok());
        assert!(!value.joint_pass());
    }

    #[test]
    fn awaiting_adjudication_requires_all_stages_but_no_gate_verdicts() {
        let batch = batch();
        let mut value = campaign(&batch);
        value.lifecycle_status = CampaignLifecycleStatus::AwaitingAdjudication;
        value.discovery_gate = gate(CampaignGate::Discovery, GateVerdict::NotEvaluated);
        value.learning_gate = gate(CampaignGate::Learning, GateVerdict::NotEvaluated);
        assert!(value.validate().is_ok());
        assert!(!value.joint_pass());
    }

    #[test]
    fn non_completed_campaign_cannot_claim_joint_pass_even_when_gate_refs_pass() {
        let batch = batch();
        let mut value = campaign(&batch);
        value.lifecycle_status = CampaignLifecycleStatus::Stopped;
        value.terminal_reason = Some("operator stopped after evaluation".into());
        assert!(value.validate().is_ok());
        assert!(!value.joint_pass());
    }

    #[test]
    fn idempotent_completed_resubmissions_share_one_stage_job_identity() {
        let batch = batch();
        let mut value = campaign(&batch);
        let mut replay = value.attempt_receipts[0].clone();
        replay.attempt_id = "attempt-stage-1-2-idempotent".into();
        replay.attempt_index = 2;
        replay.lab_job_receipt_ref = Some("asb-lab-job:job-1-replay-response".into());
        replay.lab_job_receipt_sha256 = Some(h('6'));
        replay.cost_receipt_ref = "cost:attempt-stage-1-2".into();
        replay.cost_receipt_sha256 = h('7');
        value.attempt_receipts.push(replay);
        assert!(value.validate().is_ok());
    }

    #[test]
    fn idempotent_attempts_for_one_job_must_share_payload_and_result_manifest() {
        let batch = batch();
        let mut value = campaign(&batch);
        let mut replay = value.attempt_receipts[0].clone();
        replay.attempt_id = "attempt-stage-1-2-idempotent".into();
        replay.attempt_index = 2;
        replay.lab_job_receipt_ref = Some("asb-lab-job:job-1-replay-response".into());
        replay.lab_job_receipt_sha256 = Some(h('6'));
        replay.cost_receipt_ref = "cost:attempt-stage-1-2".into();
        replay.cost_receipt_sha256 = h('7');
        replay.request_payload_sha256 = h('9');
        value.attempt_receipts.push(replay);
        assert!(value.validate().is_err());
    }

    #[test]
    fn distinct_completed_lab_jobs_for_one_stage_are_rejected() {
        let batch = batch();
        let mut value = campaign(&batch);
        let mut second = value.attempt_receipts[0].clone();
        second.attempt_id = "attempt-stage-1-second-job".into();
        second.attempt_index = 2;
        second.lab_job_id = Some("job-other".into());
        second.lab_job_receipt_ref = Some("asb-lab-job:job-other".into());
        second.lab_job_receipt_sha256 = Some(h('6'));
        second.cost_receipt_ref = "cost:attempt-stage-1-second-job".into();
        second.cost_receipt_sha256 = h('7');
        value.attempt_receipts.push(second);
        assert!(value.validate().is_err());
    }

    #[test]
    fn cost_receipt_refs_must_be_unique_across_attempts() {
        let batch = batch();
        let mut value = campaign(&batch);
        let mut failed = value.attempt_receipts[0].clone();
        failed.attempt_id = "failed-attempt".into();
        failed.attempt_index = 1;
        failed.disposition = AsBenchAttemptDisposition::Failed;
        failed.result_manifest_sha256 = None;
        failed.terminal_reason = Some("first job failed".into());
        let mut completed = value.attempt_receipts[0].clone();
        completed.attempt_id = "completed-attempt".into();
        completed.attempt_index = 2;
        completed.cost_receipt_ref = failed.cost_receipt_ref.clone();
        value.attempt_receipts = vec![failed, completed];
        value.stage_receipts[0].attempt_id = "completed-attempt".into();
        assert!(value.validate().is_err());
    }

    #[test]
    fn in_progress_cannot_claim_all_stages_are_complete_even_without_stage_projection() {
        let batch = batch();
        let mut value = campaign(&batch);
        value.lifecycle_status = CampaignLifecycleStatus::InProgress;
        value.stage_receipts.clear();
        assert!(value.validate().is_err());
    }

    #[test]
    fn in_progress_may_preserve_completed_prefix_and_pending_next_stage() {
        let batch = batch();
        let mut value = campaign(&batch);
        value.expected_stage_count = 2;
        value.lifecycle_status = CampaignLifecycleStatus::InProgress;
        let mut pending = value.attempt_receipts[0].clone();
        pending.attempt_id = "stage-2-pending".into();
        pending.stage = 2;
        pending.attempt_index = 1;
        pending.disposition = AsBenchAttemptDisposition::Running;
        pending.lab_job_receipt_ref = Some("asb-lab-job:stage-2".into());
        pending.lab_job_receipt_sha256 = Some(h('6'));
        pending.result_manifest_sha256 = None;
        pending.cost_receipt_ref = "cost:stage-2".into();
        pending.terminal_reason = None;
        value.attempt_receipts.push(pending);
        assert!(value.validate().is_ok());
    }

    #[test]
    fn awaiting_adjudication_can_carry_one_independent_gate_result() {
        let batch = batch();
        let mut value = campaign(&batch);
        value.lifecycle_status = CampaignLifecycleStatus::AwaitingAdjudication;
        value.discovery_gate = gate(CampaignGate::Discovery, GateVerdict::Passed);
        value.learning_gate = gate(CampaignGate::Learning, GateVerdict::NotEvaluated);
        assert!(value.validate().is_ok());
        assert!(!value.joint_pass());
    }

    #[test]
    fn completed_campaign_requires_both_gate_evaluations() {
        let batch = batch();
        let mut value = campaign(&batch);
        value.discovery_gate = gate(CampaignGate::Discovery, GateVerdict::NotEvaluated);
        assert!(value.validate().is_err());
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
        let first_batch = batch();
        let mut second_batch = first_batch.clone();
        second_batch.stage = 2;
        let mut value = campaign(&first_batch);
        let first_job_ref = value.stage_receipts[0].lab_job_receipt_ref.clone();
        let second_attempt = AsBenchAttemptReceiptRefV1 {
            attempt_id: "attempt-stage-2-1".into(),
            stage: 2,
            attempt_index: 1,
            request_payload_sha256: second_batch.payload_sha256().unwrap(),
            disposition: AsBenchAttemptDisposition::Completed,
            lab_job_id: Some("job-2".into()),
            lab_job_receipt_ref: Some("asb-lab-job:job-2".into()),
            lab_job_receipt_sha256: Some(h('6')),
            result_manifest_sha256: Some(h('7')),
            cost_receipt_ref: "cost:attempt-stage-2-1".into(),
            cost_receipt_sha256: h('8'),
            cost_completeness: CostCompleteness::Partial,
            terminal_reason: None,
        };
        value.expected_stage_count = 2;
        value.attempt_receipts.push(second_attempt.clone());
        value.stage_receipts.push(AsBenchStageReceiptRefV1 {
            stage: 2,
            attempt_id: second_attempt.attempt_id.clone(),
            lab_job_id: second_attempt.lab_job_id.clone().unwrap(),
            request_payload_sha256: second_attempt.request_payload_sha256.clone(),
            lab_job_receipt_ref: second_attempt.lab_job_receipt_ref.clone().unwrap(),
            lab_job_receipt_sha256: second_attempt.lab_job_receipt_sha256.clone().unwrap(),
            result_manifest_sha256: second_attempt.result_manifest_sha256.clone().unwrap(),
        });
        assert!(value.validate().is_ok());

        let mut duplicate_job = value.clone();
        duplicate_job.stage_receipts[1].lab_job_receipt_ref = first_job_ref;
        duplicate_job.attempt_receipts[1].lab_job_receipt_ref =
            Some(duplicate_job.stage_receipts[1].lab_job_receipt_ref.clone());
            duplicate_job.attempt_ledger_sha256.clone();
        assert!(duplicate_job.validate().is_err());

        let mut duplicate_payload = value;
        duplicate_payload.stage_receipts[1].request_payload_sha256 =
            duplicate_payload.stage_receipts[0].request_payload_sha256.clone();
        duplicate_payload.attempt_receipts[1].request_payload_sha256 =
            duplicate_payload.attempt_receipts[0].request_payload_sha256.clone();
            duplicate_payload.attempt_ledger_sha256.clone();
        assert!(duplicate_payload.validate().is_err());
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
