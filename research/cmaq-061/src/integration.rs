#![forbid(unsafe_code)]

//! Receipt-bound integration between the C061 predictable encoder and the
//! C058 capital-renewal e-process. The encoder version advances only after
//! C058 returns a committed RenewalUpdate and a matching typed receipt.

use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use cmaq_058_exact_restart_renewal::{CapitalRestartRenewalMonitor, RenewalUpdate};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    EncoderError, EvidenceCommitReceipt, EvidenceCommitRequest, PredictableEncoder,
};

const RECEIPT_DOMAIN: &[u8] =
    b"LUMINOUS-DYNAMICS/CMAQ-061/C058-PARENT-RECEIPT/V1\0";

/// One replayable event in the combined encoder/C058 state machine.
/// The raw context and ordered pair are retained so a fresh genesis instance
/// can recompute the same encoder output, C058 factor and receipt.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct EncoderRenewalJournalEntry {
    pub schema_version: String,
    pub sequence: u64,
    pub pair_id: String,
    pub context: Vec<f64>,
    pub raw_x: Vec<f64>,
    pub raw_y: Vec<f64>,
    pub encoder_version_before: u64,
    pub encoder_digest_before: String,
    pub receipt: EvidenceCommitReceipt,
}

pub const RENEWAL_JOURNAL_SCHEMA_VERSION: &str = "CMAQ-061-C058-RENEWAL-JOURNAL-V1";
pub const RENEWAL_CHECKPOINT_SCHEMA_VERSION: &str = "CMAQ-061-C058-RENEWAL-CHECKPOINT-V1";
const RENEWAL_JOURNAL_RECORD_DOMAIN: &[u8] =
    b"LUMINOUS-DYNAMICS/CMAQ-061/RENEWAL-JOURNAL-RECORD/V1\0";
const ZERO_JOURNAL_HEAD: &str =
    "0000000000000000000000000000000000000000000000000000000000000000";
const MAX_RENEWAL_JOURNAL_ROWS: u64 = 5_000_000;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RenewalJournalCheckpoint {
    pub schema_version: String,
    pub journal_record_count: u64,
    pub journal_head_sha256: String,
    pub encoder_version: u64,
    pub encoder_digest: String,
    pub parent_sequence: u64,
    pub parent_state_sha256: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct JournalEnvelope {
    schema_version: String,
    previous_record_sha256: String,
    record_sha256: String,
    entry: EncoderRenewalJournalEntry,
}

fn journal_record_sha256(envelope: &JournalEnvelope) -> Result<String, String> {
    let mut unsigned = envelope.clone();
    unsigned.record_sha256.clear();
    let bytes = serde_json::to_vec(&unsigned)
        .map_err(|error| format!("serialize unsigned journal envelope: {error}"))?;
    let mut hasher = Sha256::new();
    hasher.update(RENEWAL_JOURNAL_RECORD_DOMAIN);
    hasher.update(bytes);
    Ok(hex(&hasher.finalize()))
}

/// Append-only journal abstraction. Implementations must return an error for
/// any outcome they cannot confirm; the caller then quarantines the combined
/// monitor because the C058 parent may already have advanced.
pub trait EvidenceJournal {
    fn append(&mut self, entry: &EncoderRenewalJournalEntry) -> Result<(), String>;
}

/// Single-writer JSONL journal. Each record is flushed and sync_all'd before
/// returning success. This is local-filesystem durability, not a replicated
/// log or a multi-writer transaction coordinator.
#[derive(Debug)]
pub struct JsonlEvidenceJournal {
    path: PathBuf,
    head_sha256: String,
    record_count: u64,
}

impl JsonlEvidenceJournal {
    /// Open a single-writer journal and verify its entire existing hash chain.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, std::io::Error> {
        let path = path.as_ref().to_path_buf();
        let (head_sha256, record_count) = if path.exists() {
            let envelopes = Self::read_envelopes(&path).map_err(|error| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, error)
            })?;
            let head = envelopes.last()
                .map(|record| record.record_sha256.clone())
                .unwrap_or_else(|| ZERO_JOURNAL_HEAD.to_string());
            (head, envelopes.len() as u64)
        } else {
            (ZERO_JOURNAL_HEAD.to_string(), 0)
        };
        OpenOptions::new().create(true).append(true).open(&path)?;
        Ok(Self { path, head_sha256, record_count })
    }

    /// The current chain head should be pinned in a separate trusted checkpoint
    /// or signed run manifest if truncation of the final journal tail must be detected.
    pub fn head_sha256(&self) -> &str {
        &self.head_sha256
    }

    pub fn record_count(&self) -> u64 {
        self.record_count
    }

    fn read_envelopes(path: &Path) -> Result<Vec<JournalEnvelope>, String> {
        let file = File::open(path).map_err(|error| format!("open renewal journal: {error}"))?;
        let reader = BufReader::new(file);
        let mut envelopes = Vec::new();
        let mut expected_previous = ZERO_JOURNAL_HEAD.to_string();
        for (line_index, line) in reader.lines().enumerate() {
            let line = line.map_err(|error| format!("read journal line {}: {error}", line_index + 1))?;
            if line.trim().is_empty() {
                return Err(format!("blank renewal journal line {}", line_index + 1));
            }
            if envelopes.len() as u64 >= MAX_RENEWAL_JOURNAL_ROWS {
                return Err(format!("renewal journal exceeds {MAX_RENEWAL_JOURNAL_ROWS} rows"));
            }
            let envelope = serde_json::from_str::<JournalEnvelope>(&line)
                .map_err(|error| format!("journal line {}: {error}", line_index + 1))?;
            if envelope.schema_version != RENEWAL_JOURNAL_SCHEMA_VERSION
                || envelope.entry.schema_version != RENEWAL_JOURNAL_SCHEMA_VERSION
            {
                return Err(format!("unexpected renewal journal schema on line {}", line_index + 1));
            }
            if envelope.previous_record_sha256 != expected_previous {
                return Err(format!("renewal journal chain predecessor mismatch on line {}", line_index + 1));
            }
            let actual_digest = journal_record_sha256(&envelope)?;
            if actual_digest != envelope.record_sha256 {
                return Err(format!("renewal journal record digest mismatch on line {}", line_index + 1));
            }
            expected_previous = envelope.record_sha256.clone();
            envelopes.push(envelope);
        }
        Ok(envelopes)
    }

    pub fn read_all(path: impl AsRef<Path>) -> Result<Vec<EncoderRenewalJournalEntry>, String> {
        Ok(Self::read_envelopes(path.as_ref())?
            .into_iter()
            .map(|envelope| envelope.entry)
            .collect())
    }
}

impl EvidenceJournal for JsonlEvidenceJournal {
    fn append(&mut self, entry: &EncoderRenewalJournalEntry) -> Result<(), String> {
        if self.record_count >= MAX_RENEWAL_JOURNAL_ROWS {
            return Err(format!("renewal journal exceeds {MAX_RENEWAL_JOURNAL_ROWS} rows"));
        }
        if entry.schema_version != RENEWAL_JOURNAL_SCHEMA_VERSION {
            return Err("refusing to append an unknown renewal journal schema".into());
        }
        let mut envelope = JournalEnvelope {
            schema_version: RENEWAL_JOURNAL_SCHEMA_VERSION.to_string(),
            previous_record_sha256: self.head_sha256.clone(),
            record_sha256: String::new(),
            entry: entry.clone(),
        };
        envelope.record_sha256 = journal_record_sha256(&envelope)?;

        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|error| format!("open renewal journal for append: {error}"))?;
        serde_json::to_writer(&mut file, &envelope)
            .map_err(|error| format!("serialize renewal journal envelope: {error}"))?;
        file.write_all(b"\\n")
            .map_err(|error| format!("append renewal journal newline: {error}"))?;
        file.flush()
            .map_err(|error| format!("flush renewal journal: {error}"))?;
        file.sync_all()
            .map_err(|error| format!("sync renewal journal: {error}"))?;
        self.head_sha256 = envelope.record_sha256;
        self.record_count = self.record_count.saturating_add(1);
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum EncoderRenewalError {
    Encoder(EncoderError),
    ParentRejected(String),
    JournalWriteFailed(String),
    ReplayMismatch(String),
    MissingCommittedParentUpdate,
}

impl fmt::Display for EncoderRenewalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for EncoderRenewalError {}

impl From<EncoderError> for EncoderRenewalError {
    fn from(value: EncoderError) -> Self {
        Self::Encoder(value)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct EncoderRenewalUpdate {
    pub parent: RenewalUpdate,
    pub receipt: EvidenceCommitReceipt,
    pub encoder_version_before: u64,
    pub encoder_version_after: u64,
    pub encoder_digest_before: String,
    pub encoder_digest_after: String,
}

/// One encoder version plus one C058 parent evidence state.
///
/// The caller supplies the C058 monitor built from its registered typed
/// null/risk plan and fixed kernel inventory. C061 never creates a parallel
/// alpha allocator or kernel portfolio.
#[derive(Clone, Debug)]
pub struct EncoderRenewalMonitor {
    encoder: PredictableEncoder,
    parent: CapitalRestartRenewalMonitor,
    learning_rate: f64,
    max_parameter_step: f64,
}

impl EncoderRenewalMonitor {
    pub fn new(
        encoder: PredictableEncoder,
        parent: CapitalRestartRenewalMonitor,
        learning_rate: f64,
        max_parameter_step: f64,
    ) -> Result<Self, EncoderError> {
        if !learning_rate.is_finite() || !(0.0..=1.0).contains(&learning_rate) {
            return Err(EncoderError::InvalidLearningRate);
        }
        if !max_parameter_step.is_finite() || max_parameter_step <= 0.0 {
            return Err(EncoderError::InvalidNormBound);
        }
        Ok(Self {
            encoder,
            parent,
            learning_rate,
            max_parameter_step,
        })
    }

    pub fn encoder_version(&self) -> u64 {
        self.encoder.version()
    }

    pub fn encoder_digest(&self) -> &str {
        self.encoder.digest()
    }

    pub fn is_quarantined(&self) -> bool {
        self.encoder.is_quarantined() || self.parent.is_quarantined()
    }

    pub fn observations_seen(&self) -> u64 {
        self.parent.observations_seen()
    }

    pub fn parent(&self) -> &CapitalRestartRenewalMonitor {
        &self.parent
    }

    /// In-memory convenience path. For crash recovery, prefer
    /// `observe_pair_with_journal` and retain its JSONL event log.
    pub fn observe_pair(
        &mut self,
        sequence: u64,
        pair_id: &str,
        context: &[f64],
        raw_x: &[f64],
        raw_y: &[f64],
    ) -> Result<EncoderRenewalUpdate, EncoderRenewalError> {
        self.observe_pair_inner(sequence, pair_id, context, raw_x, raw_y, None, None)
    }

    /// Commit one pair and append its exact inputs plus parent receipt to a
    /// journal before allowing the encoder version to advance.
    pub fn observe_pair_with_journal<J: EvidenceJournal>(
        &mut self,
        sequence: u64,
        pair_id: &str,
        context: &[f64],
        raw_x: &[f64],
        raw_y: &[f64],
        journal: &mut J,
    ) -> Result<EncoderRenewalUpdate, EncoderRenewalError> {
        self.observe_pair_inner(
            sequence,
            pair_id,
            context,
            raw_x,
            raw_y,
            Some(journal),
            None,
        )
    }

    /// Export a checkpoint that must be stored/signed outside the journal if
    /// truncation of the final log tail is in the threat model.
    pub fn create_journal_checkpoint(
        &self,
        journal: &JsonlEvidenceJournal,
    ) -> Result<RenewalJournalCheckpoint, EncoderRenewalError> {
        let parent_sequence = self.parent.observations_seen();
        if parent_sequence != self.encoder.version()
            || journal.record_count() != parent_sequence
        {
            return Err(EncoderRenewalError::ReplayMismatch(
                "encoder, parent and journal sequence counts do not agree".into(),
            ));
        }
        Ok(RenewalJournalCheckpoint {
            schema_version: RENEWAL_CHECKPOINT_SCHEMA_VERSION.to_string(),
            journal_record_count: journal.record_count(),
            journal_head_sha256: journal.head_sha256().to_string(),
            encoder_version: self.encoder.version(),
            encoder_digest: self.encoder.digest().to_string(),
            parent_sequence,
            parent_state_sha256: parent_state_sha256(&self.parent),
        })
    }

    /// Compare the current replayed state and reopened journal against an
    /// externally pinned checkpoint. This detects a cleanly truncated tail
    /// when the expected checkpoint is stored separately.
    pub fn verify_journal_checkpoint(
        &self,
        checkpoint: &RenewalJournalCheckpoint,
        journal: &JsonlEvidenceJournal,
    ) -> Result<(), EncoderRenewalError> {
        let actual = self.create_journal_checkpoint(journal)?;
        if checkpoint.schema_version != RENEWAL_CHECKPOINT_SCHEMA_VERSION
            || checkpoint != &actual
        {
            return Err(EncoderRenewalError::ReplayMismatch(
                "replayed monitor/journal state differs from the pinned checkpoint".into(),
            ));
        }
        Ok(())
    }

    /// Replay the available journal and require exact agreement with an
    /// externally retained checkpoint before declaring recovery complete.
    pub fn replay_verified_checkpoint(
        &mut self,
        entries: &[EncoderRenewalJournalEntry],
        checkpoint: &RenewalJournalCheckpoint,
        journal: &JsonlEvidenceJournal,
    ) -> Result<(), EncoderRenewalError> {
        self.replay_verified(entries)?;
        if let Err(error) = self.verify_journal_checkpoint(checkpoint, journal) {
            self.encoder.quarantined = true;
            return Err(error);
        }
        Ok(())
    }

    /// Rebuild a fresh genesis monitor from a previously read journal.
    /// Each record is replayed through the current encoder and C058 code; the
    /// recomputed receipt must equal the stored receipt before replay advances.
    pub fn replay_verified(
        &mut self,
        entries: &[EncoderRenewalJournalEntry],
    ) -> Result<(), EncoderRenewalError> {
        for entry in entries {
            if entry.schema_version != RENEWAL_JOURNAL_SCHEMA_VERSION
                || entry.sequence != self.observations_seen().saturating_add(1)
                || entry.encoder_version_before != self.encoder_version()
                || entry.encoder_digest_before != self.encoder_digest()
            {
                return Err(EncoderRenewalError::ReplayMismatch(format!(
                    "journal state identity mismatch at sequence {}",
                    entry.sequence
                )));
            }
            self.observe_pair_inner(
                entry.sequence,
                &entry.pair_id,
                &entry.context,
                &entry.raw_x,
                &entry.raw_y,
                None,
                Some(&entry.receipt),
            )?;
        }
        Ok(())
    }

    fn observe_pair_inner(
        &mut self,
        sequence: u64,
        pair_id: &str,
        context: &[f64],
        raw_x: &[f64],
        raw_y: &[f64],
        mut journal: Option<&mut dyn EvidenceJournal>,
        expected_receipt: Option<&EvidenceCommitReceipt>,
    ) -> Result<EncoderRenewalUpdate, EncoderRenewalError> {
        if self.parent.is_quarantined() {
            return Err(EncoderRenewalError::Encoder(EncoderError::AlreadyQuarantined));
        }
        let encoded = self.encoder.encode_pair_with_context(
            sequence,
            context,
            raw_x,
            raw_y,
        )?;
        let prepared = self.encoder.prepare_next_version_for_contextual_pair(
            &encoded,
            context,
            raw_x,
            raw_y,
            self.learning_rate,
            self.max_parameter_step,
        )?;

        let encoder_version_before = self.encoder.version();
        let encoder_digest_before = self.encoder.digest().to_string();
        let parent = &mut self.parent;
        let mut committed_parent: Option<RenewalUpdate> = None;
        let mut parent_rejection: Option<String> = None;
        let mut journal_error: Option<String> = None;
        let mut replay_error: Option<String> = None;

        let receipt_result = self.encoder.commit_after_evidence_receipt(
            prepared,
            |request: &EvidenceCommitRequest| {
                let renewal = match parent.observe_pair(
                    sequence,
                    pair_id,
                    context,
                    &encoded.x,
                    &encoded.y,
                ) {
                    Ok(update) => update,
                    Err(error) => {
                        // C058 validates and stages every fallible operation
                        // before committing its child policy; after that it
                        // performs only already-staged in-memory assignments.
                        parent_rejection = Some(error.to_string());
                        return Err(EncoderError::EvidenceCommitRejected);
                    }
                };

                let factor_digest = renewal.factor_batch_sha256.clone();
                let evidence_trace_digest = parent_receipt_digest(request, &renewal);
                let receipt = EvidenceCommitReceipt::from_request(
                    request,
                    factor_digest,
                    evidence_trace_digest,
                )?;

                if let Some(expected) = expected_receipt {
                    if expected != &receipt {
                        replay_error = Some(format!(
                            "recomputed parent receipt differs at sequence {}",
                            sequence
                        ));
                        return Err(EncoderError::EvidenceReceiptMismatch);
                    }
                }

                if let Some(journal_writer) = journal.as_deref_mut() {
                    let entry = EncoderRenewalJournalEntry {
                        schema_version: RENEWAL_JOURNAL_SCHEMA_VERSION.to_string(),
                        sequence,
                        pair_id: pair_id.to_string(),
                        context: context.to_vec(),
                        raw_x: raw_x.to_vec(),
                        raw_y: raw_y.to_vec(),
                        encoder_version_before,
                        encoder_digest_before: encoder_digest_before.clone(),
                        receipt: receipt.clone(),
                    };
                    if let Err(error) = journal_writer.append(&entry) {
                        journal_error = Some(error);
                        return Err(EncoderError::PersistenceOutcomeUncertain);
                    }
                }

                committed_parent = Some(renewal);
                Ok(receipt)
            },
        );

        let receipt = match receipt_result {
            Ok(receipt) => receipt,
            Err(EncoderError::EvidenceCommitRejected) => {
                return Err(EncoderRenewalError::ParentRejected(
                    parent_rejection.unwrap_or_else(|| {
                        "C058 rejected the transaction before committing".to_string()
                    }),
                ));
            }
            Err(EncoderError::PersistenceOutcomeUncertain) => {
                return Err(EncoderRenewalError::JournalWriteFailed(
                    journal_error.unwrap_or_else(|| {
                        "journal append outcome is uncertain".to_string()
                    }),
                ));
            }
            Err(EncoderError::EvidenceReceiptMismatch) if replay_error.is_some() => {
                return Err(EncoderRenewalError::ReplayMismatch(
                    replay_error.unwrap_or_else(|| "receipt mismatch during replay".to_string()),
                ));
            }
            Err(error) => return Err(EncoderRenewalError::Encoder(error)),
        };

        let renewal = match committed_parent {
            Some(update) => update,
            None => {
                // This state is unreachable for the closure above. Treat it as
                // an uncertain cross-component commit and fail closed.
                self.encoder.quarantined = true;
                return Err(EncoderRenewalError::MissingCommittedParentUpdate);
            }
        };

        Ok(EncoderRenewalUpdate {
            parent: renewal,
            receipt,
            encoder_version_before,
            encoder_version_after: self.encoder.version(),
            encoder_digest_before,
            encoder_digest_after: self.encoder.digest().to_string(),
        })
    }
}

fn parent_state_sha256(parent: &CapitalRestartRenewalMonitor) -> String {
    let mut h = Sha256::new();
    h.update(b"LUMINOUS-DYNAMICS/CMAQ-061/C058-PARENT-STATE/V1\0");
    h.update(parent.observations_seen().to_be_bytes());
    h.update(parent.horizon_cap().to_be_bytes());
    h.update((parent.expert_count() as u64).to_be_bytes());
    h.update((parent.restart_state_count() as u64).to_be_bytes());
    h.update(parent.manifest_sha256().as_bytes());
    h.update(parent.policy_sha256().as_bytes());
    h.update(parent.policy_trace_sha256().as_bytes());
    h.update(parent.log_mixture_e_value().to_bits().to_be_bytes());
    h.update(parent.log_threshold().to_bits().to_be_bytes());
    h.update([u8::from(parent.is_quarantined())]);
    let future = parent.future_start_mass();
    h.update(future.numerator().to_be_bytes());
    h.update(future.denominator().to_be_bytes());
    hex(&h.finalize())
}

/// Digest the complete parent receipt payload after C058 has committed its
/// in-memory update. The factor-batch digest is carried separately as factor_sha256.
fn parent_receipt_digest(
    request: &EvidenceCommitRequest,
    update: &RenewalUpdate,
) -> String {
    let mut h = Sha256::new();
    h.update(RECEIPT_DOMAIN);
    h.update(request.sequence.to_be_bytes());
    h.update(request.context_sha256.as_bytes());
    h.update(request.pair_sha256.as_bytes());
    h.update(request.encoded_pair_sha256.as_bytes());
    h.update(request.encoder_version.to_be_bytes());
    h.update(request.encoder_digest.as_bytes());
    h.update(request.next_encoder_digest.as_bytes());
    h.update(update.policy_sha256.as_bytes());
    h.update(update.policy_trace_sha256.as_bytes());
    h.update(update.factor_batch_sha256.as_bytes());
    h.update(update.log_mixture_e_value.to_bits().to_be_bytes());
    h.update(update.log_threshold.to_bits().to_be_bytes());
    h.update([u8::from(update.quarantined)]);
    h.update(update.start_prior.numerator().to_be_bytes());
    h.update(update.start_prior.denominator().to_be_bytes());
    h.update(update.future_start_mass.numerator().to_be_bytes());
    h.update(update.future_start_mass.denominator().to_be_bytes());
    h.update(update.future_start_posterior.to_bits().to_be_bytes());

    for kernel in &update.kernels {
        h.update((kernel.expert_id.len() as u64).to_be_bytes());
        h.update(kernel.expert_id.as_bytes());
        h.update(kernel.prior_weight.numerator().to_be_bytes());
        h.update(kernel.prior_weight.denominator().to_be_bytes());
        h.update(kernel.log_restart_wealth.to_bits().to_be_bytes());
        h.update(kernel.posterior_weight.to_bits().to_be_bytes());
        h.update(kernel.log_cumulative_factor_wealth.to_bits().to_be_bytes());
    }
    for factor in &update.expert_factors {
        h.update((factor.expert_id.len() as u64).to_be_bytes());
        h.update(factor.expert_id.as_bytes());
        h.update(factor.response_map_sha256.as_bytes());
        h.update(factor.covariate_map_sha256.as_bytes());
        h.update(factor.betting_factor.to_bits().to_be_bytes());
        h.update(factor.log_factor.to_bits().to_be_bytes());
        h.update(factor.log_e_value.to_bits().to_be_bytes());
    }
    hex(&h.finalize())
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        output.push(DIGITS[(byte >> 4) as usize] as char);
        output.push(DIGITS[(byte & 0x0f) as usize] as char);
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use cmaq_046_convex_target_approachability::BoxTarget;
    use cmaq_048_fourier_kernel_approachability::FourierFeatureMap;
    use cmaq_053_compositional_risk_budget::{FleetBudgetPlan, FleetScope, Rational};
    use cmaq_054_evidence_adaptive_kernel_family::KernelExpertConfig;
    use cmaq_056_typed_null_manifest::{KernelFamilyManifest, NullCalibration, TypedRiskPlan};

    const A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    const C: &str = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
    const D: &str = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";
    const E: &str = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee";
    const F: &str = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";

    fn configurations() -> Vec<KernelExpertConfig> {
        let target = BoxTarget::new(vec![-0.01; 4], vec![0.01; 4]).unwrap();
        vec![
            KernelExpertConfig {
                expert_id: "low-frequency".into(),
                response_map: FourierFeatureMap::new(
                    2,
                    vec![vec![0.5, 0.25]],
                    A.into(),
                ).unwrap(),
                covariate_map: FourierFeatureMap::new(
                    1,
                    vec![vec![0.5]],
                    B.into(),
                ).unwrap(),
                target: target.clone(),
                prior_weight: Rational::new(1, 2).unwrap(),
                target_sha256: C.into(),
                response_reference_sha256: E.into(),
                covariate_reference_sha256: F.into(),
            },
            KernelExpertConfig {
                expert_id: "high-frequency".into(),
                response_map: FourierFeatureMap::new(
                    2,
                    vec![vec![2.0, 1.5]],
                    D.into(),
                ).unwrap(),
                covariate_map: FourierFeatureMap::new(
                    1,
                    vec![vec![1.5]],
                    E.into(),
                ).unwrap(),
                target,
                prior_weight: Rational::new(1, 2).unwrap(),
                target_sha256: C.into(),
                response_reference_sha256: E.into(),
                covariate_reference_sha256: F.into(),
            },
        ]
    }

    fn parent(horizon: u64) -> CapitalRestartRenewalMonitor {
        let configs = configurations();
        let manifest =
            KernelFamilyManifest::build(&configs, NullCalibration::direct_v1()).unwrap();
        let fleet = FleetBudgetPlan::new(
            Rational::probability(1, 20).unwrap(),
            A.into(),
            B.into(),
        ).unwrap();
        let scope = FleetScope {
            stream_id: "cmaq061-encoder-c058".into(),
            asset_id: "asset-encoder".into(),
            evidence_channel_id: "conditional-paired".into(),
            asset_index: 1,
            evidence_channel_index: 1,
            deployment_index: 1,
        };
        let local = fleet.local_alpha_for(&scope).unwrap();
        let plan = TypedRiskPlan::new(
            &fleet,
            scope,
            local.divided_by_integer(2).unwrap(),
            &manifest,
        ).unwrap();
        CapitalRestartRenewalMonitor::new(
            &plan,
            &manifest,
            &configs,
            0.5,
            horizon,
        ).unwrap()
    }

    fn adapter() -> EncoderRenewalMonitor {
        let encoder = PredictableEncoder::new(
            vec![vec![0.5, -0.25], vec![0.1, 0.8]],
            1.0,
        ).unwrap();
        EncoderRenewalMonitor::new(encoder, parent(64), 0.01, 0.001).unwrap()
    }

    struct FailingJournal;

    impl EvidenceJournal for FailingJournal {
        fn append(&mut self, _entry: &EncoderRenewalJournalEntry) -> Result<(), String> {
            Err("injected fsync/append uncertainty".into())
        }
    }

    #[test]
    fn synced_jsonl_journal_replays_encoder_and_c058_from_genesis() {
        let path = std::env::temp_dir().join(format!(
            "cmaq061-renewal-journal-{}.jsonl",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);

        let mut source = adapter();
        let journal_head;
        let checkpoint;
        {
            let mut journal = JsonlEvidenceJournal::open(&path).unwrap();
            source.observe_pair_with_journal(
                1,
                "pair-1",
                &[0.25],
                &[0.2, 0.4],
                &[0.7, -0.1],
                &mut journal,
            ).unwrap();
            source.observe_pair_with_journal(
                2,
                "pair-2",
                &[-0.5],
                &[0.1, -0.2],
                &[0.3, 0.6],
                &mut journal,
            ).unwrap();
            journal_head = journal.head_sha256().to_string();
            checkpoint = source.create_journal_checkpoint(&journal).unwrap();
        }

        assert_eq!(journal_head.len(), 64);
        let reopened = JsonlEvidenceJournal::open(&path).unwrap();
        assert_eq!(reopened.head_sha256(), journal_head);
        drop(reopened);
        let entries = JsonlEvidenceJournal::read_all(&path).unwrap();
        assert_eq!(entries.len(), 2);
        let mut replay = adapter();
        replay.replay_verified_checkpoint(&entries, &checkpoint, &reopened).unwrap();

        assert_eq!(replay.encoder_version(), source.encoder_version());
        assert_eq!(replay.encoder_digest(), source.encoder_digest());
        assert_eq!(replay.observations_seen(), source.observations_seen());
        assert_eq!(replay.parent().policy_trace_sha256(), source.parent().policy_trace_sha256());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn external_checkpoint_detects_clean_truncation_of_final_journal_tail() {
        let path = std::env::temp_dir().join(format!(
            "cmaq061-truncated-journal-{}.jsonl",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);
        let mut source = adapter();
        let checkpoint;
        {
            let mut journal = JsonlEvidenceJournal::open(&path).unwrap();
            source.observe_pair_with_journal(
                1, "pair-1", &[0.25], &[0.2, 0.4], &[0.7, -0.1], &mut journal,
            ).unwrap();
            source.observe_pair_with_journal(
                2, "pair-2", &[-0.5], &[0.1, -0.2], &[0.3, 0.6], &mut journal,
            ).unwrap();
            checkpoint = source.create_journal_checkpoint(&journal).unwrap();
        }

        let contents = std::fs::read_to_string(&path).unwrap();
        let mut records = contents.lines().collect::<Vec<_>>();
        assert_eq!(records.len(), 2);
        records.pop();
        std::fs::write(&path, format!("{}\n", records.join("\n"))).unwrap();

        let truncated = JsonlEvidenceJournal::open(&path).unwrap();
        assert_eq!(truncated.record_count(), 1);
        let entries = JsonlEvidenceJournal::read_all(&path).unwrap();
        let mut replay = adapter();
        let result = replay.replay_verified_checkpoint(&entries, &checkpoint, &truncated);
        assert!(matches!(result, Err(EncoderRenewalError::ReplayMismatch(_))));
        assert_eq!(replay.observations_seen(), 1);
        assert_eq!(replay.encoder_version(), 1);
        assert!(replay.is_quarantined());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn jsonl_journal_hash_chain_detects_record_tampering() {
        let path = std::env::temp_dir().join(format!(
            "cmaq061-corrupt-journal-{}.jsonl",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);
        let mut source = adapter();
        {
            let mut journal = JsonlEvidenceJournal::open(&path).unwrap();
            source.observe_pair_with_journal(
                1,
                "pair-1",
                &[0.25],
                &[0.2, 0.4],
                &[0.7, -0.1],
                &mut journal,
            ).unwrap();
        }
        let contents = std::fs::read_to_string(&path).unwrap();
        let tampered = contents.replace("\"pair-1\"", "\"pair-x\"");
        assert_ne!(contents, tampered);
        std::fs::write(&path, tampered).unwrap();
        assert!(JsonlEvidenceJournal::read_all(&path).unwrap_err().contains("digest mismatch"));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn uncertain_journal_append_quarantines_after_parent_memory_commit() {
        let mut monitor = adapter();
        let result = monitor.observe_pair_with_journal(
            1,
            "pair-1",
            &[0.25],
            &[0.2, 0.4],
            &[0.7, -0.1],
            &mut FailingJournal,
        );
        assert!(matches!(
            result,
            Err(EncoderRenewalError::JournalWriteFailed(_))
        ));
        assert_eq!(monitor.encoder_version(), 0);
        // C058 may already be ahead in memory; the combined monitor must halt.
        assert_eq!(monitor.observations_seen(), 1);
        assert!(monitor.is_quarantined());
    }

    #[test]
    fn replay_rejects_tampered_receipt_before_advancing_encoder() {
        let path = std::env::temp_dir().join(format!(
            "cmaq061-tampered-journal-{}.jsonl",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);

        let mut source = adapter();
        {
            let mut journal = JsonlEvidenceJournal::open(&path).unwrap();
            source.observe_pair_with_journal(
                1,
                "pair-1",
                &[0.25],
                &[0.2, 0.4],
                &[0.7, -0.1],
                &mut journal,
            ).unwrap();
        }
        let mut entries = JsonlEvidenceJournal::read_all(&path).unwrap();
        entries[0].receipt.factor_sha256 = "0".repeat(64);

        let mut replay = adapter();
        let result = replay.replay_verified(&entries);
        assert!(matches!(result, Err(EncoderRenewalError::ReplayMismatch(_))));
        assert_eq!(replay.encoder_version(), 0);
        assert_eq!(replay.observations_seen(), 1);
        assert!(replay.is_quarantined());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn parent_c058_commit_receipt_advances_encoder_after_matching_context_pair() {
        let mut monitor = adapter();
        let update = monitor.observe_pair(
            1,
            "pair-1",
            &[0.25],
            &[0.2, 0.4],
            &[0.7, -0.1],
        ).unwrap();

        assert_eq!(update.encoder_version_before, 0);
        assert_eq!(update.encoder_version_after, 1);
        assert_eq!(monitor.observations_seen(), 1);
        assert_eq!(update.parent.sequence, 1);
        assert_eq!(update.receipt.sequence, 1);
        assert_eq!(update.receipt.context_sha256, super::super::digest_context(&[0.25]));
        assert_eq!(update.receipt.factor_sha256, update.parent.factor_batch_sha256);
        assert_eq!(update.receipt.evidence_trace_sha256.len(), 64);
        assert_ne!(update.encoder_digest_before, update.encoder_digest_after);
    }

    #[test]
    fn c058_precommit_rejection_leaves_encoder_and_parent_unchanged() {
        let mut monitor = adapter();
        let result = monitor.observe_pair(
            1,
            "",
            &[0.25],
            &[0.2, 0.4],
            &[0.7, -0.1],
        );
        assert!(matches!(
            result,
            Err(EncoderRenewalError::ParentRejected(_))
        ));
        assert_eq!(monitor.encoder_version(), 0);
        assert_eq!(monitor.observations_seen(), 0);
        assert!(!monitor.is_quarantined());
    }
}
