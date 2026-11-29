//! Append-only attempt and inclusive-cost contract for AS-Bench campaigns.
//!
//! This module composes with the canonical JobStatus/LabJob lifecycle in
//! job_lifecycle.rs. It does not implement API polling, request transport,
//! result verification, cost metering, signer authentication or oracle access.
//!
//! The canonical digest is an integrity commitment only. A separate verifier
//! must authenticate the adapter and reconcile the attempt list against the
//! authoritative Lab API ledger before claiming denominator completeness.

use crate::job_lifecycle::JobStatus;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

pub const ATTEMPT_LEDGER_SCHEMA_VERSION: u16 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttemptDisposition {
    NotSubmitted,
    RejectedBeforeSubmission,
    RejectedByLab,
    JobObserved,
    TimedOut,
    Aborted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CostCompleteness {
    Complete,
    Partial,
    Unknown,
}

/// Some(0) means measured zero; None means unmeasured/unreported.
/// Monetary values use micro-USD; experiment_units use the campaign's
/// declared unit and must not be combined across campaigns without conversion.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttemptCostV1 {
    pub inference_tokens: Option<u64>,
    pub cpu_millis: Option<u64>,
    pub accelerator_millis: Option<u64>,
    pub wall_clock_millis: Option<u64>,
    pub experiment_units: Option<u64>,
    pub data_cost_microusd: Option<u64>,
    pub human_review_millis: Option<u64>,
}

impl AttemptCostV1 {
    fn observed_dimensions(&self) -> usize {
        [
            self.inference_tokens,
            self.cpu_millis,
            self.accelerator_millis,
            self.wall_clock_millis,
            self.experiment_units,
            self.data_cost_microusd,
            self.human_review_millis,
        ]
        .iter()
        .filter(|value| value.is_some())
        .count()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttemptCostReceiptV1 {
    pub receipt_ref: String,
    /// Digest of the cost receipt bytes, supplied by the cost-accounting owner.
    pub receipt_sha256: String,
    pub completeness: CostCompleteness,
    pub cost: AttemptCostV1,
}

impl AttemptCostReceiptV1 {
    pub fn validate(&self) -> Result<(), AttemptLedgerError> {
        if self.receipt_ref.trim().is_empty() {
            return Err(AttemptLedgerError::MissingCostReceipt);
        }
        validate_sha256(&self.receipt_sha256)?;
        let measured = self.cost.observed_dimensions();
        match self.completeness {
            CostCompleteness::Complete if measured != 7 => {
                Err(AttemptLedgerError::IncompleteCostMarkedComplete)
            }
            CostCompleteness::Partial if measured == 0 || measured == 7 => {
                Err(AttemptLedgerError::InvalidPartialCost)
            }
            CostCompleteness::Unknown if measured != 0 => {
                Err(AttemptLedgerError::UnknownCostContainsMeasurements)
            }
            _ => Ok(()),
        }
    }
}

/// One immutable observation of the existing Lab API job lifecycle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JobStatusObservationV1 {
    /// One-based, contiguous observation sequence within an attempt.
    pub observation_index: u32,
    /// Client-observed Unix epoch milliseconds; nondecreasing within the attempt.
    pub observed_at_ms: u64,
    pub status: JobStatus,
    /// Exact response receipt for this status observation.
    pub receipt_ref: String,
    pub receipt_sha256: String,
}

/// One logical candidate/API attempt. API job states are the existing
/// JobStatus type; this enum adds only attempt-level preflight/reject/timeout
/// outcomes around that canonical job lifecycle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttemptRecordV1 {
    pub attempt_id: String,
    pub stage: u32,
    /// One-based, contiguous ordinal within the stage.
    pub attempt_index: u32,
    /// Digest of the exact ordered candidate payload, including on preflight rejects.
    pub request_payload_sha256: String,
    pub disposition: AttemptDisposition,
    /// Latest observed API status, retained as a compatibility summary.
    pub job_status: Option<JobStatus>,
    /// Append-only sequence of every observed Lab job state response. The last
    /// item must match job_status and the summary receipt fields below.
    pub job_status_observations: Vec<JobStatusObservationV1>,
    /// API response receipt, including rejected requests, if submitted.
    pub lab_receipt_ref: Option<String>,
    pub lab_receipt_sha256: Option<String>,
    /// Accepted Lab job identity, if a job was created.
    pub job_id: Option<String>,
    /// Present only after the existing API contract validated a completed result batch.
    pub result_manifest_sha256: Option<String>,
    pub cost_receipt: AttemptCostReceiptV1,
    pub terminal_reason: Option<String>,
}

impl AttemptRecordV1 {
    fn validate_job_status_observations(&self) -> Result<(), AttemptLedgerError> {
        if self.job_status_observations.is_empty() {
            return Err(AttemptLedgerError::MissingJobStatusObservations);
        }
        let mut previous_time = None;
        let mut previous_status = None;
        for (index, observation) in self.job_status_observations.iter().enumerate() {
            if observation.observation_index != (index + 1) as u32
                || observation.receipt_ref.trim().is_empty()
                || validate_sha256(&observation.receipt_sha256).is_err()
            {
                return Err(AttemptLedgerError::InvalidJobStatusObservationIndex);
            }
            if previous_time.is_some_and(|time| observation.observed_at_ms < time) {
                return Err(AttemptLedgerError::NonMonotonicJobStatusObservationTime);
            }
            if let Some(previous) = previous_status {
                let previous_terminal = matches!(previous, JobStatus::Completed | JobStatus::Failed);
                if (previous_terminal && observation.status != previous)
                    || status_rank(observation.status) < status_rank(previous)
                {
                    return Err(AttemptLedgerError::InvalidJobStatusTransition);
                }
            }
            previous_time = Some(observation.observed_at_ms);
            previous_status = Some(observation.status);
        }

        let last = self
            .job_status_observations
            .last()
            .ok_or(AttemptLedgerError::MissingJobStatusObservations)?;
        if self.job_status != Some(last.status)
            || self.lab_receipt_ref.as_deref() != Some(last.receipt_ref.as_str())
            || self.lab_receipt_sha256.as_deref() != Some(last.receipt_sha256.as_str())
        {
            return Err(AttemptLedgerError::JobStatusSummaryMismatch);
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<(), AttemptLedgerError> {
        if self.attempt_id.trim().is_empty() || self.stage == 0 || self.attempt_index == 0 {
            return Err(AttemptLedgerError::InvalidAttemptIdentity);
        }
        validate_sha256(&self.request_payload_sha256)?;
        self.cost_receipt.validate()?;

        match self.disposition {
            AttemptDisposition::NotSubmitted | AttemptDisposition::RejectedBeforeSubmission => {
                if self.job_status.is_some()
                    || !self.job_status_observations.is_empty()
                    || self.lab_receipt_ref.is_some()
                    || self.lab_receipt_sha256.is_some()
                    || self.job_id.is_some()
                    || self.result_manifest_sha256.is_some()
                {
                    return Err(AttemptLedgerError::PreSubmissionHasLabMetadata);
                }
                require_reason(self.terminal_reason.as_deref())?;
            }
            AttemptDisposition::RejectedByLab => {
                require_lab_receipt(self)?;
                if self.job_status.is_some()
                    || !self.job_status_observations.is_empty()
                    || self.job_id.is_some()
                    || self.result_manifest_sha256.is_some()
                {
                    return Err(AttemptLedgerError::RejectedRequestHasJob);
                }
                require_reason(self.terminal_reason.as_deref())?;
            }
            AttemptDisposition::JobObserved => {
                require_lab_receipt(self)?;
                if self.job_id.as_deref().is_none_or(|job_id| job_id.trim().is_empty()) {
                    return Err(AttemptLedgerError::MissingJobId);
                }
                let status = self.job_status.ok_or(AttemptLedgerError::MissingJobStatus)?;
                self.validate_job_status_observations()?;
                match status {
                    JobStatus::Queued | JobStatus::Running => {
                        if self.result_manifest_sha256.is_some() || self.terminal_reason.is_some() {
                            return Err(AttemptLedgerError::PendingJobHasTerminalData);
                        }
                    }
                    JobStatus::Completed => {
                        validate_sha256(
                            self.result_manifest_sha256
                                .as_deref()
                                .ok_or(AttemptLedgerError::MissingResultManifest)?,
                        )?;
                        if self.terminal_reason.is_some() {
                            return Err(AttemptLedgerError::CompletedJobHasFailureReason);
                        }
                    }
                    JobStatus::Failed => {
                        if self.result_manifest_sha256.is_some() {
                            return Err(AttemptLedgerError::FailedJobHasResultManifest);
                        }
                        require_reason(self.terminal_reason.as_deref())?;
                    }
                }
            }
            AttemptDisposition::TimedOut | AttemptDisposition::Aborted => {
                require_reason(self.terminal_reason.as_deref())?;
                if self.result_manifest_sha256.is_some() {
                    return Err(AttemptLedgerError::NonCompletedHasResultManifest);
                }
                if self.job_status.is_some_and(|status| matches!(status, JobStatus::Completed | JobStatus::Failed)) {
                    return Err(AttemptLedgerError::TerminalJobMarkedTimeoutOrAbort);
                }
                match (
                    self.job_status,
                    self.lab_receipt_ref.as_deref(),
                    self.lab_receipt_sha256.as_deref(),
                    self.job_id.as_deref(),
                ) {
                    (None, None, None, None) => {
                        if !self.job_status_observations.is_empty() {
                            return Err(AttemptLedgerError::JobStatusSummaryMismatch);
                        }
                    }
                    (None, None, Some(_), None) => {
                        return Err(AttemptLedgerError::IncompleteJobMetadata);
                    }
                    (Some(status @ (JobStatus::Queued | JobStatus::Running)), Some(receipt), Some(digest), Some(job_id))
                        if !receipt.trim().is_empty() && !job_id.trim().is_empty() =>
                    {
                        let _ = status;
                        validate_sha256(digest)?;
                        self.validate_job_status_observations()?;
                    }
                    _ => return Err(AttemptLedgerError::IncompleteJobMetadata),
                }
            }
        }
        Ok(())
    }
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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttemptLedgerV1 {
    pub schema_version: u16,
    pub campaign_id: String,
    pub compatibility_manifest_sha256: String,
    pub expected_stage_count: u32,
    pub lifecycle_status: CampaignLifecycleStatus,
    /// Required for NotStarted and terminal non-success outcomes.
    pub terminal_reason: Option<String>,
    /// Canonical order: stage ascending, then attempt_index ascending.
    pub attempts: Vec<AttemptRecordV1>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AttemptLedgerError {
    UnsupportedSchemaVersion,
    EmptyCampaignId,
    InvalidStageCount,
    EmptyAttemptLedger,
    InvalidAttemptIdentity,
    InvalidDigest,
    MissingCostReceipt,
    IncompleteCostMarkedComplete,
    InvalidPartialCost,
    UnknownCostContainsMeasurements,
    MissingReason,
    PreSubmissionHasLabMetadata,
    RejectedRequestHasJob,
    MissingLabReceipt,
    MissingJobId,
    MissingJobStatus,
    MissingJobStatusObservations,
    InvalidJobStatusObservationIndex,
    NonMonotonicJobStatusObservationTime,
    InvalidJobStatusTransition,
    JobStatusSummaryMismatch,
    PendingJobHasTerminalData,
    MissingResultManifest,
    CompletedJobHasFailureReason,
    FailedJobHasResultManifest,
    NonCompletedHasResultManifest,
    CompletedJobMarkedTimeoutOrAbort,
    TerminalJobMarkedTimeoutOrAbort,
    IncompleteJobMetadata,
    StageOutOfRange,
    StageOrderDecreased,
    DuplicateAttemptId,
    DuplicateCostReceipt,
    LabJobIdReusedAcrossStages,
    IdempotentJobAttemptMismatch,
    InvalidCampaignLifecycle,
    NonContiguousAttemptIndex { stage: u32, expected: u32, actual: u32 },
}

impl std::fmt::Display for AttemptLedgerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for AttemptLedgerError {}

impl AttemptLedgerV1 {
    pub fn validate(&self) -> Result<(), AttemptLedgerError> {
        if self.schema_version != ATTEMPT_LEDGER_SCHEMA_VERSION {
            return Err(AttemptLedgerError::UnsupportedSchemaVersion);
        }
        if self.campaign_id.trim().is_empty() {
            return Err(AttemptLedgerError::EmptyCampaignId);
        }
        if self.expected_stage_count == 0 {
            return Err(AttemptLedgerError::InvalidStageCount);
        }
        validate_sha256(&self.compatibility_manifest_sha256)?;
        if self.attempts.is_empty()
            && self.lifecycle_status != CampaignLifecycleStatus::NotStarted
        {
            return Err(AttemptLedgerError::EmptyAttemptLedger);
        }
        if !self.attempts.is_empty()
            && self.lifecycle_status == CampaignLifecycleStatus::NotStarted
        {
            return Err(AttemptLedgerError::InvalidCampaignLifecycle);
        }

        match self.lifecycle_status {
            CampaignLifecycleStatus::NotStarted => require_reason(self.terminal_reason.as_deref())?,
            CampaignLifecycleStatus::InProgress | CampaignLifecycleStatus::AwaitingAdjudication
                | CampaignLifecycleStatus::Completed => {
                    if self.terminal_reason.is_some() {
                        return Err(AttemptLedgerError::InvalidCampaignLifecycle);
                    }
                }
            CampaignLifecycleStatus::Failed
            | CampaignLifecycleStatus::TimedOut
            | CampaignLifecycleStatus::Aborted
            | CampaignLifecycleStatus::Stopped => {
                if self.attempts.is_empty() {
                    return Err(AttemptLedgerError::InvalidCampaignLifecycle);
                }
                require_reason(self.terminal_reason.as_deref())?;
            }
        }

        let mut attempt_ids = BTreeSet::new();
        let mut cost_receipt_ids = BTreeSet::new();
        let mut job_stage_by_id = BTreeMap::<&str, u32>::new();
        let mut job_request_payloads = BTreeMap::<&str, &str>::new();
        let mut completed_job_payloads =
            BTreeMap::<(u32, &str), (&str, &str)>::new();
        let mut next_index = BTreeMap::<u32, u32>::new();
        let mut previous_stage = 0_u32;
        for attempt in &self.attempts {
            attempt.validate()?;
            if attempt.stage > self.expected_stage_count {
                return Err(AttemptLedgerError::StageOutOfRange);
            }
            if attempt.stage < previous_stage {
                return Err(AttemptLedgerError::StageOrderDecreased);
            }
            previous_stage = attempt.stage;
            if !attempt_ids.insert(attempt.attempt_id.as_str()) {
                return Err(AttemptLedgerError::DuplicateAttemptId);
            }
            if !cost_receipt_ids.insert(attempt.cost_receipt.receipt_ref.as_str()) {
                return Err(AttemptLedgerError::DuplicateCostReceipt);
            }
            if let Some(job_id) = attempt.job_id.as_deref() {
                if job_stage_by_id
                    .insert(job_id, attempt.stage)
                    .is_some_and(|prior_stage| prior_stage != attempt.stage)
                {
                    return Err(AttemptLedgerError::LabJobIdReusedAcrossStages);
                }
                if job_request_payloads
                    .insert(job_id, attempt.request_payload_sha256.as_str())
                    .is_some_and(|prior_payload| prior_payload != attempt.request_payload_sha256)
                {
                    return Err(AttemptLedgerError::IdempotentJobAttemptMismatch);
                }
                if attempt.disposition == AttemptDisposition::JobObserved
                    && attempt.job_status == Some(JobStatus::Completed)
                {
                    let result_manifest = attempt
                        .result_manifest_sha256
                        .as_deref()
                        .ok_or(AttemptLedgerError::MissingResultManifest)?;
                    let identity = (
                        attempt.request_payload_sha256.as_str(),
                        result_manifest,
                    );
                    if completed_job_payloads
                        .insert((attempt.stage, job_id), identity)
                        .is_some_and(|previous| previous != identity)
                    {
                        return Err(AttemptLedgerError::IdempotentJobAttemptMismatch);
                    }
                }
            }
            let expected = next_index
                .get(&attempt.stage)
                .copied()
                .unwrap_or(0)
                .checked_add(1)
                .ok_or(AttemptLedgerError::InvalidAttemptIdentity)?;
            if attempt.attempt_index != expected {
                return Err(AttemptLedgerError::NonContiguousAttemptIndex {
                    stage: attempt.stage,
                    expected,
                    actual: attempt.attempt_index,
                });
            }
            next_index.insert(attempt.stage, expected);
        }

        let mut completed_jobs = BTreeMap::<u32, BTreeSet<&str>>::new();
        for attempt in &self.attempts {
            if attempt.disposition == AttemptDisposition::JobObserved
                && attempt.job_status == Some(JobStatus::Completed)
            {
                let job_id = attempt
                    .job_id
                    .as_deref()
                    .ok_or(AttemptLedgerError::MissingJobId)?;
                completed_jobs.entry(attempt.stage).or_default().insert(job_id);
            }
        }
        if completed_jobs.values().any(|jobs| jobs.len() > 1) {
            return Err(AttemptLedgerError::InvalidCampaignLifecycle);
        }
        let completed_stages: BTreeSet<u32> = completed_jobs.keys().copied().collect();
        match self.lifecycle_status {
            CampaignLifecycleStatus::AwaitingAdjudication | CampaignLifecycleStatus::Completed => {
                let expected: BTreeSet<u32> = (1..=self.expected_stage_count).collect();
                if completed_stages != expected
                    || completed_jobs.values().any(|jobs| jobs.len() != 1)
                {
                    return Err(AttemptLedgerError::InvalidCampaignLifecycle);
                }
            }
            CampaignLifecycleStatus::InProgress => {
                let expected: BTreeSet<u32> = (1..=self.expected_stage_count).collect();
                if completed_stages == expected {
                    return Err(AttemptLedgerError::InvalidCampaignLifecycle);
                }
            }
            CampaignLifecycleStatus::NotStarted
            | CampaignLifecycleStatus::Failed
            | CampaignLifecycleStatus::TimedOut
            | CampaignLifecycleStatus::Aborted
            | CampaignLifecycleStatus::Stopped => {}
        }
        Ok(())
    }

    /// Hashes canonical, domain-separated JSON. This is a byte-integrity commitment,
    /// not signer authentication and not proof that no attempts were omitted.
    pub fn canonical_sha256(&self) -> Result<String, AttemptLedgerError> {
        self.validate()?;
        let canonical = CanonicalLedgerV1 {
            domain: "luminous.sym-rsi-asb.attempt-ledger",
            schema_version: self.schema_version,
            campaign_id: &self.campaign_id,
            compatibility_manifest_sha256: &self.compatibility_manifest_sha256,
            expected_stage_count: self.expected_stage_count,
            lifecycle_status: self.lifecycle_status,
            terminal_reason: self.terminal_reason.as_deref(),
            attempts: &self.attempts,
        };
        let bytes = serde_json::to_vec(&canonical).map_err(|_| AttemptLedgerError::InvalidDigest)?;
        Ok(encode_hex(&Sha256::digest(bytes)))
    }
}

#[derive(Serialize)]
struct CanonicalLedgerV1<'a> {
    domain: &'static str,
    schema_version: u16,
    campaign_id: &'a str,
    compatibility_manifest_sha256: &'a str,
    expected_stage_count: u32,
    lifecycle_status: CampaignLifecycleStatus,
    terminal_reason: Option<&'a str>,
    attempts: &'a [AttemptRecordV1],
}

fn status_rank(status: JobStatus) -> u8 {
    match status {
        JobStatus::Queued => 0,
        JobStatus::Running => 1,
        JobStatus::Completed | JobStatus::Failed => 2,
    }
}

fn require_reason(value: Option<&str>) -> Result<(), AttemptLedgerError> {
    if value.is_some_and(|reason| !reason.trim().is_empty()) {
        Ok(())
    } else {
        Err(AttemptLedgerError::MissingReason)
    }
}

fn require_lab_receipt(attempt: &AttemptRecordV1) -> Result<(), AttemptLedgerError> {
    if attempt.lab_receipt_ref.as_deref().is_none_or(|receipt_ref| receipt_ref.trim().is_empty()) {
        return Err(AttemptLedgerError::MissingLabReceipt);
    }
    validate_sha256(
        attempt
            .lab_receipt_sha256
            .as_deref()
            .ok_or(AttemptLedgerError::MissingLabReceipt)?,
    )
}

fn validate_sha256(value: &str) -> Result<(), AttemptLedgerError> {
    if value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        Ok(())
    } else {
        Err(AttemptLedgerError::InvalidDigest)
    }
}

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        output.push(HEX[(byte >> 4) as usize] as char);
        output.push(HEX[(byte & 0x0f) as usize] as char);
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h(ch: char) -> String {
        ch.to_string().repeat(64)
    }

    fn cost(completeness: CostCompleteness) -> AttemptCostReceiptV1 {
        let cost = match completeness {
            CostCompleteness::Complete => AttemptCostV1 {
                inference_tokens: Some(100),
                cpu_millis: Some(200),
                accelerator_millis: Some(0),
                wall_clock_millis: Some(300),
                experiment_units: Some(2),
                data_cost_microusd: Some(0),
                human_review_millis: Some(0),
            },
            CostCompleteness::Partial => AttemptCostV1 {
                inference_tokens: Some(100),
                ..AttemptCostV1::default()
            },
            CostCompleteness::Unknown => AttemptCostV1::default(),
        };
        AttemptCostReceiptV1 {
            receipt_ref: "cost:attempt-1".into(),
            receipt_sha256: h('c'),
            completeness,
            cost,
        }
    }

    fn attempt(disposition: AttemptDisposition) -> AttemptRecordV1 {
        AttemptRecordV1 {
            attempt_id: "attempt-1".into(),
            stage: 1,
            attempt_index: 1,
            request_payload_sha256: h('a'),
            disposition,
            job_status: None,
            job_status_observations: Vec::new(),
            lab_receipt_ref: None,
            lab_receipt_sha256: None,
            job_id: None,
            result_manifest_sha256: None,
            cost_receipt: cost(CostCompleteness::Complete),
            terminal_reason: None,
        }
    }

    fn observe(
        value: &mut AttemptRecordV1,
        status: JobStatus,
        observed_at_ms: u64,
        receipt_ref: &str,
        receipt_sha256: String,
    ) {
        value.job_status = Some(status);
        value.lab_receipt_ref = Some(receipt_ref.to_owned());
        value.lab_receipt_sha256 = Some(receipt_sha256.clone());
        value.job_status_observations.push(JobStatusObservationV1 {
            observation_index: value.job_status_observations.len() as u32 + 1,
            observed_at_ms,
            status,
            receipt_ref: receipt_ref.to_owned(),
            receipt_sha256,
        });
    }

    fn ledger(attempts: Vec<AttemptRecordV1>) -> AttemptLedgerV1 {
        AttemptLedgerV1 {
            schema_version: ATTEMPT_LEDGER_SCHEMA_VERSION,
            campaign_id: "deepmind/nuclease-active-learning".into(),
            compatibility_manifest_sha256: h('b'),
            expected_stage_count: 4,
            lifecycle_status: CampaignLifecycleStatus::InProgress,
            terminal_reason: None,
            attempts,
        }
    }

    #[test]
    fn not_started_campaign_can_be_recorded_without_attempts() {
        let value = AttemptLedgerV1 {
            schema_version: ATTEMPT_LEDGER_SCHEMA_VERSION,
            campaign_id: "deepmind/nuclease-active-learning".into(),
            compatibility_manifest_sha256: h('b'),
            expected_stage_count: 4,
            lifecycle_status: CampaignLifecycleStatus::NotStarted,
            terminal_reason: Some("eligible episode was not dispatched".into()),
            attempts: Vec::new(),
        };
        assert!(value.validate().is_ok());
        assert!(value.canonical_sha256().is_ok());
    }

    #[test]
    fn failed_campaign_can_end_with_a_partial_stage_prefix() {
        let mut value = ledger(vec![attempt(AttemptDisposition::NotSubmitted)]);
        value.lifecycle_status = CampaignLifecycleStatus::Failed;
        value.terminal_reason = Some("budget exhausted before execution".into());
        assert!(value.validate().is_ok());
    }

    #[test]
    fn idempotent_resubmission_of_one_completed_job_counts_as_one_stage_batch() {
        let mut first = attempt(AttemptDisposition::JobObserved);
        observe(&mut first, JobStatus::Completed, 100, "lab-receipt:first", h('d'));
        first.job_id = Some("job-idempotent".into());
        first.result_manifest_sha256 = Some(h('e'));

        let mut replay = first.clone();
        replay.attempt_id = "attempt-2".into();
        replay.attempt_index = 2;
        replay.job_status_observations.clear();
        observe(&mut replay, JobStatus::Completed, 150, "lab-receipt:replay", h('f'));
        replay.cost_receipt.receipt_ref = "cost:attempt-2".into();

        let mut value = ledger(vec![first, replay]);
        value.lifecycle_status = CampaignLifecycleStatus::AwaitingAdjudication;
        assert!(value.validate().is_ok());
    }

    #[test]
    fn idempotent_attempts_must_bind_the_same_request_and_result() {
        let mut first = attempt(AttemptDisposition::JobObserved);
        observe(&mut first, JobStatus::Completed, 100, "receipt:first", h('d'));
        first.job_id = Some("job-idempotent".into());
        first.result_manifest_sha256 = Some(h('e'));

        let mut replay = first.clone();
        replay.attempt_id = "attempt-2".into();
        replay.attempt_index = 2;
        replay.job_status_observations.clear();
        observe(&mut replay, JobStatus::Completed, 150, "receipt:replay", h('f'));
        replay.cost_receipt.receipt_ref = "cost:attempt-2".into();
        assert!(ledger(vec![first.clone(), replay.clone()]).validate().is_ok());

        replay.result_manifest_sha256 = Some(h('9'));
        assert_eq!(
            ledger(vec![first.clone(), replay]).validate(),
            Err(AttemptLedgerError::IdempotentJobAttemptMismatch)
        );

        let mut changed_request = first.clone();
        changed_request.attempt_id = "attempt-3".into();
        changed_request.attempt_index = 2;
        changed_request.request_payload_sha256 = h('8');
        changed_request.job_status_observations.clear();
        observe(&mut changed_request, JobStatus::Completed, 160, "receipt:changed", h('a'));
        changed_request.cost_receipt.receipt_ref = "cost:attempt-3".into();
        assert_eq!(
            ledger(vec![first, changed_request]).validate(),
            Err(AttemptLedgerError::IdempotentJobAttemptMismatch)
        );
    }

    #[test]
    fn one_lab_job_id_cannot_be_reused_across_campaign_stages() {
        let mut first = attempt(AttemptDisposition::JobObserved);
        observe(&mut first, JobStatus::Running, 100, "lab-receipt-stage-1", h('d'));
        first.job_id = Some("same-job-id".into());

        let mut second = first.clone();
        second.attempt_id = "stage-2-attempt".into();
        second.stage = 2;
        second.attempt_index = 1;
        second.job_status_observations.clear();
        observe(&mut second, JobStatus::Running, 150, "lab-receipt-stage-2", h('e'));
        second.cost_receipt.receipt_ref = "cost:stage-2".into();

        assert_eq!(
            ledger(vec![first, second]).validate(),
            Err(AttemptLedgerError::LabJobIdReusedAcrossStages)
        );
    }

    #[test]
    fn two_distinct_completed_lab_jobs_cannot_both_complete_one_stage() {
        let mut first = attempt(AttemptDisposition::JobObserved);
        observe(&mut first, JobStatus::Completed, 100, "lab-receipt:first", h('d'));
        first.job_id = Some("job-first".into());
        first.result_manifest_sha256 = Some(h('e'));

        let mut second = first.clone();
        second.attempt_id = "attempt-2".into();
        second.attempt_index = 2;
        second.job_status_observations.clear();
        observe(&mut second, JobStatus::Completed, 150, "lab-receipt:second", h('f'));
        second.job_id = Some("job-second".into());
        second.cost_receipt.receipt_ref = "cost:attempt-2".into();

        let mut value = ledger(vec![first, second]);
        value.lifecycle_status = CampaignLifecycleStatus::AwaitingAdjudication;
        assert_eq!(value.validate(), Err(AttemptLedgerError::InvalidCampaignLifecycle));
    }

    #[test]
    fn completed_campaign_requires_a_completed_attempt_in_every_stage() {
        let mut attempts = Vec::new();
        for stage in 1..=4 {
            let mut value = attempt(AttemptDisposition::JobObserved);
            value.attempt_id = format!("attempt-{stage}");
            value.stage = stage;
            observe(&mut value, JobStatus::Completed, u64::from(stage) * 100, &format!("lab-receipt-{stage}"), h('d'));
            value.job_id = Some(format!("job-{stage}"));
            value.result_manifest_sha256 = Some(h('e'));
            value.cost_receipt.receipt_ref = format!("cost-{stage}");
            attempts.push(value);
        }
        let mut value = ledger(attempts);
        value.lifecycle_status = CampaignLifecycleStatus::Completed;
        assert!(value.validate().is_ok());
        value.attempts.pop();
        assert_eq!(
            value.validate(),
            Err(AttemptLedgerError::InvalidCampaignLifecycle)
        );
    }

    #[test]
    fn canonical_digest_is_stable_for_identical_ledgers() {
        let first = ledger(vec![attempt(AttemptDisposition::NotSubmitted)]);
        let second = ledger(vec![attempt(AttemptDisposition::NotSubmitted)]);
        assert_eq!(first.canonical_sha256().unwrap(), second.canonical_sha256().unwrap());
    }

    #[test]
    fn distinct_valid_attempt_histories_change_the_ledger_digest() {
        let first = attempt(AttemptDisposition::NotSubmitted);
        let mut second = attempt(AttemptDisposition::NotSubmitted);
        second.attempt_id = "attempt-2".into();
        second.attempt_index = 2;
        let a = ledger(vec![first.clone(), second]);
        let mut alternate = first;
        alternate.attempt_id = "attempt-1-alt".into();
        alternate.request_payload_sha256 = h('9');
        let b = ledger(vec![alternate]);
        assert_ne!(a.canonical_sha256().unwrap(), b.canonical_sha256().unwrap());
    }

    #[test]
    fn unknown_cost_is_not_coerced_to_zero() {
        let mut value = attempt(AttemptDisposition::NotSubmitted);
        value.cost_receipt = cost(CostCompleteness::Unknown);
        assert!(value.validate().is_ok());
    }

    #[test]
    fn partial_cost_requires_some_but_not_all_dimensions() {
        let mut value = attempt(AttemptDisposition::NotSubmitted);
        value.cost_receipt = cost(CostCompleteness::Partial);
        assert!(value.validate().is_ok());
        value.cost_receipt.cost = AttemptCostV1::default();
        assert_eq!(value.validate(), Err(AttemptLedgerError::InvalidPartialCost));
    }

    #[test]
    fn complete_cost_requires_every_dimension_including_measured_zero() {
        let mut value = attempt(AttemptDisposition::NotSubmitted);
        value.cost_receipt.cost = AttemptCostV1::default();
        assert_eq!(
            value.validate(),
            Err(AttemptLedgerError::IncompleteCostMarkedComplete)
        );
    }

    #[test]
    fn preflight_rejection_cannot_claim_a_lab_job() {
        let mut value = attempt(AttemptDisposition::RejectedBeforeSubmission);
        value.terminal_reason = Some("catalog mismatch".into());
        value.job_id = Some("job-1".into());
        assert_eq!(
            value.validate(),
            Err(AttemptLedgerError::PreSubmissionHasLabMetadata)
        );
    }

    #[test]
    fn whitespace_only_job_and_receipt_ids_are_rejected() {
        let mut value = attempt(AttemptDisposition::JobObserved);
        value.job_status = Some(JobStatus::Running);
        value.lab_receipt_ref = Some("   ".into());
        value.lab_receipt_sha256 = Some(h('d'));
        value.job_id = Some("job-1".into());
        assert_eq!(value.validate(), Err(AttemptLedgerError::MissingLabReceipt));

        value.lab_receipt_ref = Some("lab-request:accepted-1".into());
        value.job_id = Some("   ".into());
        assert_eq!(value.validate(), Err(AttemptLedgerError::MissingJobId));
    }

    #[test]
    fn lab_rejection_has_response_receipt_but_no_job() {
        let mut value = attempt(AttemptDisposition::RejectedByLab);
        value.terminal_reason = Some("out-of-budget request".into());
        value.lab_receipt_ref = Some("lab-request:rejected-1".into());
        value.lab_receipt_sha256 = Some(h('d'));
        assert!(value.validate().is_ok());
    }

    #[test]
    fn accepted_job_uses_existing_job_status_semantics() {
        let mut value = attempt(AttemptDisposition::JobObserved);
        observe(&mut value, JobStatus::Queued, 100, "lab-request:queued", h('d'));
        observe(&mut value, JobStatus::Running, 200, "lab-request:running", h('e'));
        value.job_id = Some("job-1".into());
        assert!(value.validate().is_ok());
        observe(&mut value, JobStatus::Failed, 300, "lab-request:failed", h('f'));
        value.terminal_reason = Some("worker failed".into());
        assert!(value.validate().is_ok());
    }

    #[test]
    fn completed_job_requires_a_validated_result_manifest() {
        let mut value = attempt(AttemptDisposition::JobObserved);
        observe(&mut value, JobStatus::Queued, 100, "lab-request:queued", h('d'));
        observe(&mut value, JobStatus::Completed, 200, "lab-request:completed", h('f'));
        value.job_id = Some("job-1".into());
        value.result_manifest_sha256 = Some(h('e'));
        assert!(value.validate().is_ok());
        value.result_manifest_sha256 = None;
        assert_eq!(value.validate(), Err(AttemptLedgerError::MissingResultManifest));
    }

    #[test]
    fn job_status_observation_history_rejects_regression_and_terminal_rewrite() {
        let mut value = attempt(AttemptDisposition::JobObserved);
        observe(&mut value, JobStatus::Running, 100, "status:running", h('d'));
        observe(&mut value, JobStatus::Queued, 200, "status:queued-again", h('e'));
        value.job_id = Some("job-1".into());
        assert_eq!(value.validate(), Err(AttemptLedgerError::InvalidJobStatusTransition));

        value = attempt(AttemptDisposition::JobObserved);
        observe(&mut value, JobStatus::Completed, 100, "status:completed", h('d'));
        observe(&mut value, JobStatus::Failed, 200, "status:rewritten-failed", h('e'));
        value.job_id = Some("job-1".into());
        value.result_manifest_sha256 = Some(h('f'));
        assert_eq!(value.validate(), Err(AttemptLedgerError::InvalidJobStatusTransition));
    }

    #[test]
    fn job_status_observation_history_rejects_time_regression_and_summary_mismatch() {
        let mut value = attempt(AttemptDisposition::JobObserved);
        observe(&mut value, JobStatus::Queued, 200, "status:queued", h('d'));
        observe(&mut value, JobStatus::Running, 100, "status:running", h('e'));
        value.job_id = Some("job-1".into());
        assert_eq!(value.validate(), Err(AttemptLedgerError::NonMonotonicJobStatusObservationTime));

        value = attempt(AttemptDisposition::JobObserved);
        observe(&mut value, JobStatus::Queued, 100, "status:queued", h('d'));
        value.job_status = Some(JobStatus::Running);
        value.job_id = Some("job-1".into());
        assert_eq!(value.validate(), Err(AttemptLedgerError::JobStatusSummaryMismatch));
    }

    #[test]
    fn accepted_job_requires_at_least_one_observed_status_receipt() {
        let mut value = attempt(AttemptDisposition::JobObserved);
        value.job_status = Some(JobStatus::Running);
        value.lab_receipt_ref = Some("status:running".into());
        value.lab_receipt_sha256 = Some(h('d'));
        value.job_id = Some("job-1".into());
        assert_eq!(value.validate(), Err(AttemptLedgerError::MissingJobStatusObservations));
    }

    #[test]
    fn timed_out_attempt_cannot_hide_a_terminal_failed_job() {
        let mut value = attempt(AttemptDisposition::TimedOut);
        observe(&mut value, JobStatus::Failed, 100, "receipt:failed", h('d'));
        value.job_id = Some("job-failed".into());
        value.terminal_reason = Some("client marked timeout after observing failure".into());
        assert_eq!(
            value.validate(),
            Err(AttemptLedgerError::TerminalJobMarkedTimeoutOrAbort)
        );
    }

    #[test]
    fn timeout_retains_last_observed_pending_job_without_results() {
        let mut value = attempt(AttemptDisposition::TimedOut);
        value.terminal_reason = Some("wait budget exhausted".into());
        observe(&mut value, JobStatus::Queued, 100, "lab-request:queued", h('d'));
        observe(&mut value, JobStatus::Running, 200, "lab-request:running", h('e'));
        value.job_id = Some("job-1".into());
        assert!(value.validate().is_ok());
    }

    #[test]
    fn attempts_keep_contiguous_stage_ordinals_and_campaign_order() {
        let first = attempt(AttemptDisposition::NotSubmitted);
        let mut second = attempt(AttemptDisposition::NotSubmitted);
        second.attempt_id = "attempt-2".into();
        second.attempt_index = 2;
        assert!(ledger(vec![first.clone(), second.clone()]).validate().is_ok());
        assert!(matches!(
            ledger(vec![first.clone(), { let mut bad = second.clone(); bad.attempt_index = 3; bad }]).validate(),
            Err(AttemptLedgerError::NonContiguousAttemptIndex { .. })
        ));
    }

    #[test]
    fn duplicate_attempt_ids_are_rejected() {
        let first = attempt(AttemptDisposition::NotSubmitted);
        let second = first.clone();
        assert_eq!(
            ledger(vec![first, second]).validate(),
            Err(AttemptLedgerError::DuplicateAttemptId)
        );
    }

    #[test]
    fn each_attempt_requires_its_own_cost_receipt_identity() {
        let first = attempt(AttemptDisposition::NotSubmitted);
        let mut second = attempt(AttemptDisposition::NotSubmitted);
        second.attempt_id = "attempt-2".into();
        second.attempt_index = 2;
        assert!(ledger(vec![first.clone(), second.clone()]).validate().is_ok());
        second.cost_receipt.receipt_ref = first.cost_receipt.receipt_ref;
        assert_eq!(
            ledger(vec![first, second]).validate(),
            Err(AttemptLedgerError::DuplicateCostReceipt)
        );
    }

    #[test]
    fn idempotent_resubmission_can_reference_the_same_lab_job() {
        let mut first = attempt(AttemptDisposition::JobObserved);
        observe(&mut first, JobStatus::Running, 100, "lab-request:first", h('d'));
        first.job_id = Some("job-idempotent-1".into());

        let mut second = first.clone();
        second.attempt_id = "attempt-2".into();
        second.attempt_index = 2;
        second.job_status_observations.clear();
        observe(&mut second, JobStatus::Running, 150, "lab-request:replayed", h('e'));
        second.cost_receipt.receipt_ref = "cost:attempt-2".into();
        second.cost_receipt.receipt_sha256 = h('f');

        let value = ledger(vec![first, second]);
        assert!(value.validate().is_ok());
        assert_eq!(
            value.attempts[0].job_id,
            value.attempts[1].job_id
        );
    }

    #[test]
    fn same_payload_can_be_retried_as_distinct_attempts() {
        let first = attempt(AttemptDisposition::NotSubmitted);
        let mut retry = attempt(AttemptDisposition::NotSubmitted);
        retry.attempt_id = "attempt-2".into();
        retry.attempt_index = 2;
        assert!(ledger(vec![first, retry]).validate().is_ok());
    }
}
