#![forbid(unsafe_code)]

//! Bounded, previsible unary encoders for sequential conditional paired tests.
//!
//! A pair is always transformed by one immutable encoder version. Any update
//! derived from that pair is staged as the *next* version and cannot be used
//! until the evidence transaction for the current pair has committed.

pub mod integration;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt;

const DOMAIN: &[u8] = b"LUMINOUS-DYNAMICS/CMAQ-061/PREVISIBLE-ENCODER/V1\0";

#[derive(Clone, Debug, PartialEq)]
pub enum EncoderError {
    InvalidDimensions,
    NonFiniteParameter,
    NonFiniteInput,
    InvalidNormBound,
    InvalidLearningRate,
    StaleTransaction,
    AlreadyCommitted,
    AlreadyQuarantined,
    EvidenceCommitRejected,
    UnboundEvidenceTransaction,
    EvidenceReceiptMismatch,
    InvalidEvidenceDigest,
    PersistenceOutcomeUncertain,
}
impl fmt::Display for EncoderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for EncoderError {}

#[derive(Clone, Debug, PartialEq)]
pub struct EncodedPair {
    pub sequence: u64,
    pub version: u64,
    pub encoder_digest: String,
    /// Digest of the pre-pair context covariate used to select/condition the factor.
    pub context_sha256: String,
    /// Digest of the exact ordered raw X/Y pair, context and sequence.
    pub pair_sha256: String,
    /// Digest of the encoder version and exact encoded pair outputs.
    pub encoded_pair_sha256: String,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub difference: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvidenceCommitRequest {
    pub sequence: u64,
    pub context_sha256: String,
    pub pair_sha256: String,
    pub encoded_pair_sha256: String,
    pub encoder_version: u64,
    pub encoder_digest: String,
    pub next_encoder_digest: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EvidenceCommitReceipt {
    pub sequence: u64,
    pub context_sha256: String,
    pub pair_sha256: String,
    pub encoded_pair_sha256: String,
    pub encoder_version: u64,
    pub encoder_digest: String,
    pub next_encoder_digest: String,
    pub factor_sha256: String,
    pub evidence_trace_sha256: String,
}

impl EvidenceCommitReceipt {
    /// Construct a typed receipt only after the parent confirms that the requested
    /// state transition committed under its declared persistence boundary. The
    /// adapter must source output digests from that committed state/record.
    pub fn from_request(
        request: &EvidenceCommitRequest,
        factor_sha256: impl Into<String>,
        evidence_trace_sha256: impl Into<String>,
    ) -> Result<Self, EncoderError> {
        let factor_sha256 = factor_sha256.into();
        let evidence_trace_sha256 = evidence_trace_sha256.into();
        if !valid_sha256(&factor_sha256) || !valid_sha256(&evidence_trace_sha256) {
            return Err(EncoderError::InvalidEvidenceDigest);
        }
        Ok(Self {
            sequence: request.sequence,
            context_sha256: request.context_sha256.clone(),
            pair_sha256: request.pair_sha256.clone(),
            encoded_pair_sha256: request.encoded_pair_sha256.clone(),
            encoder_version: request.encoder_version,
            encoder_digest: request.encoder_digest.clone(),
            next_encoder_digest: request.next_encoder_digest.clone(),
            factor_sha256,
            evidence_trace_sha256,
        })
    }
}

#[derive(Clone, Debug)]
pub struct PreparedEncoderUpdate {
    base_version: u64,
    base_digest: String,
    next_weights: Vec<Vec<f64>>,
    next_digest: String,
    pair_sequence: u64,
    context_sha256: Option<String>,
    pair_sha256: Option<String>,
    encoded_pair_sha256: Option<String>,
}

#[derive(Clone, Debug)]
pub struct PredictableEncoder {
    weights: Vec<Vec<f64>>,
    norm_bound: f64,
    version: u64,
    last_sequence: Option<u64>,
    digest: String,
    quarantined: bool,
}

impl PredictableEncoder {
    /// Construct a frozen unary map. Each row is one output coordinate.
    /// The output is deterministically clipped to the closed L2 ball.
    pub fn new(weights: Vec<Vec<f64>>, norm_bound: f64) -> Result<Self, EncoderError> {
        if weights.is_empty()
            || weights[0].is_empty()
            || weights.iter().any(|row| row.len() != weights[0].len())
        {
            return Err(EncoderError::InvalidDimensions);
        }
        if !norm_bound.is_finite() || norm_bound <= 0.0 {
            return Err(EncoderError::InvalidNormBound);
        }
        if weights.iter().flatten().any(|v| !v.is_finite()) {
            return Err(EncoderError::NonFiniteParameter);
        }
        let digest = digest_weights(&weights, norm_bound);
        Ok(Self {
            weights,
            norm_bound,
            version: 0,
            last_sequence: None,
            digest,
            quarantined: false,
        })
    }

    pub fn version(&self) -> u64 {
        self.version
    }
    pub fn digest(&self) -> &str {
        &self.digest
    }
    pub fn is_quarantined(&self) -> bool {
        self.quarantined
    }
    pub fn input_dimension(&self) -> usize {
        self.weights[0].len()
    }
    pub fn output_dimension(&self) -> usize {
        self.weights.len()
    }

    /// Apply the same frozen unary map to both members of the current pair.
    /// No state is mutated by this operation.
    pub fn encode_pair(
        &self,
        sequence: u64,
        x: &[f64],
        y: &[f64],
    ) -> Result<EncodedPair, EncoderError> {
        self.encode_pair_with_context(sequence, &[], x, y)
    }

    /// Apply the same frozen unary map to both responses while binding the
    /// pre-pair context covariate into the transaction identity.
    pub fn encode_pair_with_context(
        &self,
        sequence: u64,
        context: &[f64],
        x: &[f64],
        y: &[f64],
    ) -> Result<EncodedPair, EncoderError> {
        if self.quarantined {
            return Err(EncoderError::AlreadyQuarantined);
        }
        if x.len() != self.input_dimension() || y.len() != self.input_dimension() {
            return Err(EncoderError::InvalidDimensions);
        }
        if context.iter().chain(x).chain(y).any(|v| !v.is_finite()) {
            return Err(EncoderError::NonFiniteInput);
        }
        if self.last_sequence.is_some_and(|last| sequence <= last) {
            return Err(EncoderError::StaleTransaction);
        }
        let context_sha256 = digest_context(context);
        let pair_sha256 = digest_pair(sequence, context, x, y);
        let encoded_x = self.encode_one(x);
        let encoded_y = self.encode_one(y);
        let difference = encoded_y
            .iter()
            .zip(&encoded_x)
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>();
        let encoded_pair_sha256 = digest_encoded_pair(
            sequence,
            self.version,
            &self.digest,
            &context_sha256,
            &pair_sha256,
            &encoded_x,
            &encoded_y,
            &difference,
        );
        Ok(EncodedPair {
            sequence,
            version: self.version,
            encoder_digest: self.digest.clone(),
            context_sha256,
            pair_sha256,
            encoded_pair_sha256,
            x: encoded_x,
            y: encoded_y,
            difference,
        })
    }

    /// Stage a symmetric, bounded update for the *next* encoder version.
    /// The update uses only the unordered pair mean (x+y)/2. It cannot alter
    /// the already-returned EncodedPair or the current evidence factor.
    pub fn prepare_next_version(
        &self,
        sequence: u64,
        x: &[f64],
        y: &[f64],
        learning_rate: f64,
        max_parameter_step: f64,
    ) -> Result<PreparedEncoderUpdate, EncoderError> {
        if self.quarantined {
            return Err(EncoderError::AlreadyQuarantined);
        }
        if x.len() != self.input_dimension() || y.len() != self.input_dimension() {
            return Err(EncoderError::InvalidDimensions);
        }
        if x.iter().chain(y).any(|v| !v.is_finite()) {
            return Err(EncoderError::NonFiniteInput);
        }
        if !learning_rate.is_finite() || !(0.0..=1.0).contains(&learning_rate) {
            return Err(EncoderError::InvalidLearningRate);
        }
        if !max_parameter_step.is_finite() || max_parameter_step <= 0.0 {
            return Err(EncoderError::InvalidNormBound);
        }
        if self.last_sequence.is_some_and(|last| sequence <= last) {
            return Err(EncoderError::StaleTransaction);
        }

        let mut next = self.weights.clone();
        let mean = x
            .iter()
            .zip(y)
            .map(|(a, b)| a * 0.5 + b * 0.5)
            .collect::<Vec<_>>();
        for (row_index, row) in next.iter_mut().enumerate() {
            let activation = dot(&self.weights[row_index], &mean).tanh();
            for (weight, input) in row.iter_mut().zip(&mean) {
                let raw_step = learning_rate * activation * input;
                let step = raw_step.clamp(-max_parameter_step, max_parameter_step);
                *weight += step;
            }
        }
        if next.iter().flatten().any(|value| !value.is_finite()) {
            return Err(EncoderError::NonFiniteParameter);
        }
        let next_digest = digest_weights(&next, self.norm_bound);
        Ok(PreparedEncoderUpdate {
            base_version: self.version,
            base_digest: self.digest.clone(),
            next_weights: next,
            next_digest,
            pair_sequence: sequence,
            context_sha256: None,
            pair_sha256: None,
            encoded_pair_sha256: None,
        })
    }

    /// Stage an update bound to the exact EncodedPair receipt. The raw pair is
    /// re-digested and the encoded payload is re-verified before any update is
    /// prepared; substitutions, reordering or stale encoder versions fail.
    pub fn prepare_next_version_for_pair(
        &self,
        pair: &EncodedPair,
        raw_x: &[f64],
        raw_y: &[f64],
        learning_rate: f64,
        max_parameter_step: f64,
    ) -> Result<PreparedEncoderUpdate, EncoderError> {
        self.prepare_next_version_for_contextual_pair(
            pair,
            &[],
            raw_x,
            raw_y,
            learning_rate,
            max_parameter_step,
        )
    }

    /// Verify the exact pre-pair context and ordered response pair before
    /// staging the next encoder version.
    pub fn prepare_next_version_for_contextual_pair(
        &self,
        pair: &EncodedPair,
        context: &[f64],
        raw_x: &[f64],
        raw_y: &[f64],
        learning_rate: f64,
        max_parameter_step: f64,
    ) -> Result<PreparedEncoderUpdate, EncoderError> {
        if self.quarantined {
            return Err(EncoderError::AlreadyQuarantined);
        }
        if pair.version != self.version
            || pair.encoder_digest != self.digest
            || pair.sequence == 0
            || self.last_sequence.is_some_and(|last| pair.sequence <= last)
        {
            return Err(EncoderError::StaleTransaction);
        }
        if raw_x.len() != self.input_dimension() || raw_y.len() != self.input_dimension() {
            return Err(EncoderError::InvalidDimensions);
        }
        if context
            .iter()
            .chain(raw_x)
            .chain(raw_y)
            .any(|v| !v.is_finite())
        {
            return Err(EncoderError::NonFiniteInput);
        }
        let actual_context_sha256 = digest_context(context);
        let actual_pair_sha256 = digest_pair(pair.sequence, context, raw_x, raw_y);
        if actual_context_sha256 != pair.context_sha256 || actual_pair_sha256 != pair.pair_sha256 {
            return Err(EncoderError::EvidenceReceiptMismatch);
        }
        let actual_encoded_sha256 = digest_encoded_pair(
            pair.sequence,
            pair.version,
            &pair.encoder_digest,
            &pair.context_sha256,
            &pair.pair_sha256,
            &pair.x,
            &pair.y,
            &pair.difference,
        );
        if actual_encoded_sha256 != pair.encoded_pair_sha256 {
            return Err(EncoderError::EvidenceReceiptMismatch);
        }
        let mut prepared = self.prepare_next_version(
            pair.sequence,
            raw_x,
            raw_y,
            learning_rate,
            max_parameter_step,
        )?;
        prepared.context_sha256 = Some(pair.context_sha256.clone());
        prepared.pair_sha256 = Some(pair.pair_sha256.clone());
        prepared.encoded_pair_sha256 = Some(pair.encoded_pair_sha256.clone());
        Ok(prepared)
    }

    /// Ask the parent e-process to commit the exact pair/factor and require a
    /// receipt echoing every transaction identity before advancing the encoder.
    /// The receipt is a binding contract, not a cryptographic signature: the
    /// parent adapter remains responsible for returning it only after parent-state
    /// commit and for sourcing factor/trace digests from the committed state.
    pub fn commit_after_evidence_receipt<F>(
        &mut self,
        prepared: PreparedEncoderUpdate,
        commit_evidence: F,
    ) -> Result<EvidenceCommitReceipt, EncoderError>
    where
        F: FnOnce(&EvidenceCommitRequest) -> Result<EvidenceCommitReceipt, EncoderError>,
    {
        if self.quarantined {
            return Err(EncoderError::AlreadyQuarantined);
        }
        if prepared.base_version != self.version
            || prepared.base_digest != self.digest
            || self
                .last_sequence
                .is_some_and(|last| prepared.pair_sequence <= last)
        {
            return Err(EncoderError::StaleTransaction);
        }
        let context_sha256 = prepared
            .context_sha256
            .as_ref()
            .ok_or(EncoderError::UnboundEvidenceTransaction)?;
        let pair_sha256 = prepared
            .pair_sha256
            .as_ref()
            .ok_or(EncoderError::UnboundEvidenceTransaction)?;
        let encoded_pair_sha256 = prepared
            .encoded_pair_sha256
            .as_ref()
            .ok_or(EncoderError::UnboundEvidenceTransaction)?;
        let next_version = self
            .version
            .checked_add(1)
            .ok_or(EncoderError::StaleTransaction)?;
        let request = EvidenceCommitRequest {
            sequence: prepared.pair_sequence,
            context_sha256: context_sha256.clone(),
            pair_sha256: pair_sha256.clone(),
            encoded_pair_sha256: encoded_pair_sha256.clone(),
            encoder_version: self.version,
            encoder_digest: self.digest.clone(),
            next_encoder_digest: prepared.next_digest.clone(),
        };
        let receipt = match commit_evidence(&request) {
            Ok(receipt) => receipt,
            Err(error) => {
                // Only this explicit error means the parent confirms that no
                // evidence commit occurred. Any other callback error leaves
                // the parent outcome uncertain and therefore quarantines us.
                if error != EncoderError::EvidenceCommitRejected {
                    self.quarantined = true;
                }
                return Err(error);
            }
        };
        if receipt.sequence != request.sequence
            || receipt.context_sha256 != request.context_sha256
            || receipt.pair_sha256 != request.pair_sha256
            || receipt.encoded_pair_sha256 != request.encoded_pair_sha256
            || receipt.encoder_version != request.encoder_version
            || receipt.encoder_digest != request.encoder_digest
            || receipt.next_encoder_digest != request.next_encoder_digest
            || !valid_sha256(&receipt.factor_sha256)
            || !valid_sha256(&receipt.evidence_trace_sha256)
        {
            // A mismatched receipt may follow a parent-state commit. Do not
            // let this encoder produce or stage further observations until an
            // explicit reconciliation process restores a shared checkpoint.
            self.quarantined = true;
            return Err(EncoderError::EvidenceReceiptMismatch);
        }
        self.weights = prepared.next_weights;
        self.digest = prepared.next_digest;
        self.version = next_version;
        self.last_sequence = Some(prepared.pair_sequence);
        Ok(receipt)
    }

    /// Legacy ordering callback. Parent integrations should use the
    /// receipt-bound method above; this method does not bind a committed factor
    /// to the exact raw/encoded pair.
    pub fn commit_after_evidence<F>(
        &mut self,
        prepared: PreparedEncoderUpdate,
        commit_evidence: F,
    ) -> Result<(), EncoderError>
    where
        F: FnOnce(u64, &str) -> bool,
    {
        if self.quarantined {
            return Err(EncoderError::AlreadyQuarantined);
        }
        if prepared.base_version != self.version
            || prepared.base_digest != self.digest
            || self
                .last_sequence
                .is_some_and(|last| prepared.pair_sequence <= last)
        {
            return Err(EncoderError::StaleTransaction);
        }
        let next_version = self
            .version
            .checked_add(1)
            .ok_or(EncoderError::StaleTransaction)?;
        if !commit_evidence(self.version, &self.digest) {
            return Err(EncoderError::EvidenceCommitRejected);
        }
        self.weights = prepared.next_weights;
        self.digest = prepared.next_digest;
        self.version = next_version;
        self.last_sequence = Some(prepared.pair_sequence);
        Ok(())
    }

    fn encode_one(&self, input: &[f64]) -> Vec<f64> {
        let mut output = self
            .weights
            .iter()
            .map(|row| dot(row, input).tanh())
            .collect::<Vec<_>>();
        let norm = output.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm > self.norm_bound {
            let scale = self.norm_bound / norm;
            for value in &mut output {
                *value *= scale;
            }
        }
        output
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

const PAIR_DOMAIN: &[u8] = b"LUMINOUS-DYNAMICS/CMAQ-061/RAW-PAIR/V1\0";
const ENCODED_PAIR_DOMAIN: &[u8] = b"LUMINOUS-DYNAMICS/CMAQ-061/ENCODED-PAIR/V1\0";

fn digest_context(context: &[f64]) -> String {
    let mut h = Sha256::new();
    h.update(b"LUMINOUS-DYNAMICS/CMAQ-061/CONTEXT/V1\0");
    h.update((context.len() as u64).to_be_bytes());
    for value in context {
        h.update(canonical(*value).to_be_bytes());
    }
    format!("{:x}", h.finalize())
}

fn digest_pair(sequence: u64, context: &[f64], x: &[f64], y: &[f64]) -> String {
    let mut h = Sha256::new();
    h.update(PAIR_DOMAIN);
    h.update(sequence.to_be_bytes());
    h.update(digest_context(context).as_bytes());
    h.update((x.len() as u64).to_be_bytes());
    h.update((y.len() as u64).to_be_bytes());
    for value in x.iter().chain(y) {
        h.update(canonical(*value).to_be_bytes());
    }
    format!("{:x}", h.finalize())
}

fn digest_encoded_pair(
    sequence: u64,
    version: u64,
    encoder_digest: &str,
    context_sha256: &str,
    pair_sha256: &str,
    x: &[f64],
    y: &[f64],
    difference: &[f64],
) -> String {
    let mut h = Sha256::new();
    h.update(ENCODED_PAIR_DOMAIN);
    h.update(sequence.to_be_bytes());
    h.update(version.to_be_bytes());
    h.update(encoder_digest.as_bytes());
    h.update(context_sha256.as_bytes());
    h.update(pair_sha256.as_bytes());
    for values in [x, y, difference] {
        h.update((values.len() as u64).to_be_bytes());
        for value in values {
            h.update(canonical(*value).to_be_bytes());
        }
    }
    format!("{:x}", h.finalize())
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn digest_weights(weights: &[Vec<f64>], norm_bound: f64) -> String {
    let mut h = Sha256::new();
    h.update(DOMAIN);
    h.update((weights.len() as u64).to_be_bytes());
    h.update((weights[0].len() as u64).to_be_bytes());
    h.update(canonical(norm_bound).to_be_bytes());
    for row in weights {
        for value in row {
            h.update(canonical(*value).to_be_bytes());
        }
    }
    format!("{:x}", h.finalize())
}

fn canonical(value: f64) -> u64 {
    if value == 0.0 {
        0.0f64.to_bits()
    } else {
        value.to_bits()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_receipt_binds_exact_pair_encoder_and_parent_evidence() {
        let mut encoder = encoder();
        let x = [0.2, 0.4];
        let y = [0.7, -0.1];
        let pair = encoder.encode_pair(7, &x, &y).unwrap();
        let prepared = encoder
            .prepare_next_version_for_pair(&pair, &x, &y, 0.01, 0.001)
            .unwrap();
        let old_digest = encoder.digest().to_string();
        let receipt = encoder
            .commit_after_evidence_receipt(prepared, |request| {
                assert_eq!(request.sequence, 7);
                assert_eq!(request.pair_sha256, pair.pair_sha256);
                assert_eq!(request.encoded_pair_sha256, pair.encoded_pair_sha256);
                assert_eq!(request.encoder_version, pair.version);
                assert_eq!(request.encoder_digest, old_digest);
                EvidenceCommitReceipt::from_request(
                    request,
                    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                    "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                )
            })
            .unwrap();
        assert_eq!(receipt.sequence, 7);
        assert_eq!(encoder.version(), 1);
        assert_ne!(encoder.digest(), old_digest);
    }

    #[test]
    fn contextual_pair_receipt_rejects_context_substitution() {
        let encoder = encoder();
        let context = [0.25, -0.5];
        let x = [0.2, 0.4];
        let y = [0.7, -0.1];
        let pair = encoder
            .encode_pair_with_context(3, &context, &x, &y)
            .unwrap();

        assert_eq!(pair.context_sha256, digest_context(&context));
        assert!(matches!(
            encoder.prepare_next_version_for_contextual_pair(
                &pair,
                &[0.25, -0.25],
                &x,
                &y,
                0.01,
                0.001,
            ),
            Err(EncoderError::EvidenceReceiptMismatch)
        ));
        assert!(
            encoder
                .prepare_next_version_for_contextual_pair(&pair, &context, &x, &y, 0.01, 0.001,)
                .is_ok()
        );
    }

    #[test]
    fn raw_pair_substitution_and_encoded_pair_tampering_are_rejected() {
        let encoder = encoder();
        let x = [0.2, 0.4];
        let y = [0.7, -0.1];
        let pair = encoder.encode_pair(1, &x, &y).unwrap();
        assert!(matches!(
            encoder.prepare_next_version_for_pair(&pair, &x, &[0.7, -0.2], 0.01, 0.001),
            Err(EncoderError::EvidenceReceiptMismatch)
        ));
        let mut tampered = pair.clone();
        tampered.x[0] += 0.01;
        assert!(matches!(
            encoder.prepare_next_version_for_pair(&tampered, &x, &y, 0.01, 0.001),
            Err(EncoderError::EvidenceReceiptMismatch)
        ));
    }

    #[test]
    fn mismatched_parent_receipt_does_not_advance_encoder() {
        let mut encoder = encoder();
        let x = [0.2, 0.4];
        let y = [0.7, -0.1];
        let pair = encoder.encode_pair(1, &x, &y).unwrap();
        let prepared = encoder
            .prepare_next_version_for_pair(&pair, &x, &y, 0.01, 0.001)
            .unwrap();
        let old_digest = encoder.digest().to_string();
        let result = encoder.commit_after_evidence_receipt(prepared, |request| {
            let mut wrong = request.clone();
            wrong.sequence += 1;
            EvidenceCommitReceipt::from_request(
                &wrong,
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            )
        });
        assert!(matches!(result, Err(EncoderError::EvidenceReceiptMismatch)));
        assert_eq!(encoder.version(), 0);
        assert_eq!(encoder.digest(), old_digest);
        assert!(encoder.is_quarantined());
        assert!(matches!(
            encoder.encode_pair(2, &[0.2, 0.4], &[0.7, -0.1]),
            Err(EncoderError::AlreadyQuarantined)
        ));
    }

    #[test]
    fn uncertain_parent_outcome_quarantines_encoder() {
        let mut encoder = encoder();
        let x = [0.2, 0.4];
        let y = [0.7, -0.1];
        let pair = encoder.encode_pair(1, &x, &y).unwrap();
        let prepared = encoder
            .prepare_next_version_for_pair(&pair, &x, &y, 0.01, 0.001)
            .unwrap();
        let result = encoder.commit_after_evidence_receipt(prepared, |_request| {
            Err(EncoderError::InvalidEvidenceDigest)
        });
        assert!(matches!(result, Err(EncoderError::InvalidEvidenceDigest)));
        assert!(encoder.is_quarantined());
        assert_eq!(encoder.version(), 0);
        assert!(matches!(
            encoder.encode_pair(2, &x, &y),
            Err(EncoderError::AlreadyQuarantined)
        ));
        assert!(matches!(
            encoder.prepare_next_version(2, &x, &y, 0.01, 0.001),
            Err(EncoderError::AlreadyQuarantined)
        ));
    }

    #[test]
    fn explicit_parent_rejection_without_commit_does_not_quarantine() {
        let mut encoder = encoder();
        let x = [0.2, 0.4];
        let y = [0.7, -0.1];
        let pair = encoder.encode_pair(1, &x, &y).unwrap();
        let prepared = encoder
            .prepare_next_version_for_pair(&pair, &x, &y, 0.01, 0.001)
            .unwrap();
        let result = encoder.commit_after_evidence_receipt(prepared, |_request| {
            Err(EncoderError::EvidenceCommitRejected)
        });
        assert!(matches!(result, Err(EncoderError::EvidenceCommitRejected)));
        assert!(!encoder.is_quarantined());
        assert_eq!(encoder.version(), 0);
        assert!(encoder.encode_pair(2, &x, &y).is_ok());
    }

    #[test]
    fn unbound_update_cannot_use_receipt_commit_path() {
        let mut encoder = encoder();
        let prepared = encoder
            .prepare_next_version(1, &[0.2, 0.4], &[0.7, -0.1], 0.01, 0.001)
            .unwrap();
        let result = encoder.commit_after_evidence_receipt(prepared, |_request| {
            unreachable!("unbound updates must be rejected before the parent callback")
        });
        assert!(matches!(
            result,
            Err(EncoderError::UnboundEvidenceTransaction)
        ));
        assert_eq!(encoder.version(), 0);
    }

    fn encoder() -> PredictableEncoder {
        PredictableEncoder::new(vec![vec![0.5, -0.25], vec![0.1, 0.8]], 1.0).unwrap()
    }

    #[test]
    fn same_unary_map_is_applied_to_both_pair_members() {
        let encoder = encoder();
        let pair = encoder.encode_pair(1, &[0.2, 0.4], &[0.7, -0.1]).unwrap();
        let x_again = encoder.encode_pair(1, &[0.2, 0.4], &[0.2, 0.4]).unwrap();
        assert_eq!(pair.x, x_again.x);
        assert_eq!(pair.version, 0);
        assert_eq!(pair.encoder_digest, encoder.digest());
    }

    #[test]
    fn output_is_inside_configured_ball() {
        let encoder = encoder();
        let pair = encoder.encode_pair(1, &[1e6, -1e6], &[-1e6, 1e6]).unwrap();
        for output in [&pair.x, &pair.y] {
            let norm = output.iter().map(|v| v * v).sum::<f64>().sqrt();
            assert!(norm <= 1.0 + 1e-12);
        }
    }

    #[test]
    fn staging_does_not_change_current_version_or_digest() {
        let encoder = encoder();
        let version = encoder.version();
        let digest = encoder.digest().to_string();
        let staged = encoder
            .prepare_next_version(1, &[0.2, 0.4], &[0.7, -0.1], 0.01, 0.001)
            .unwrap();
        assert_eq!(encoder.version(), version);
        assert_eq!(encoder.digest(), digest);
        assert_ne!(staged.next_digest, digest);
    }

    #[test]
    fn next_version_update_is_pair_order_invariant() {
        let encoder = encoder();
        let forward = encoder
            .prepare_next_version(1, &[0.2, 0.4], &[0.7, -0.1], 0.01, 0.001)
            .unwrap();
        let reverse = encoder
            .prepare_next_version(1, &[0.7, -0.1], &[0.2, 0.4], 0.01, 0.001)
            .unwrap();
        assert_eq!(forward.next_digest, reverse.next_digest);
    }

    #[test]
    fn pair_difference_changes_sign_when_pair_order_is_swapped() {
        let encoder = encoder();
        let forward = encoder.encode_pair(1, &[0.2, 0.4], &[0.7, -0.1]).unwrap();
        let reverse = encoder.encode_pair(1, &[0.7, -0.1], &[0.2, 0.4]).unwrap();
        for (a, b) in forward.difference.iter().zip(&reverse.difference) {
            assert!((a + b).abs() < 1e-12);
        }
    }

    #[test]
    fn only_commit_advances_version_and_rejects_replay() {
        let mut encoder = encoder();
        let staged = encoder
            .prepare_next_version(1, &[0.2, 0.4], &[0.7, -0.1], 0.01, 0.001)
            .unwrap();
        encoder
            .commit_after_evidence(staged.clone(), |_, _| true)
            .unwrap();
        assert_eq!(encoder.version(), 1);
        assert!(matches!(
            encoder.commit_after_evidence(staged, |_, _| true),
            Err(EncoderError::StaleTransaction)
        ));
    }

    #[test]
    fn nonfinite_and_invalid_inputs_fail_closed() {
        let encoder = encoder();
        assert!(matches!(
            encoder.encode_pair(1, &[f64::NAN, 0.0], &[0.0, 0.0]),
            Err(EncoderError::NonFiniteInput)
        ));
        assert!(matches!(
            encoder.prepare_next_version(1, &[0.0, 0.0], &[0.0, 0.0], 1.1, 0.01),
            Err(EncoderError::InvalidLearningRate)
        ));
        assert!(PredictableEncoder::new(vec![vec![1.0], vec![1.0, 2.0]], 1.0).is_err());
    }

    #[test]
    fn rejected_evidence_commit_does_not_advance_encoder() {
        let mut encoder = encoder();
        let digest = encoder.digest().to_string();
        let staged = encoder
            .prepare_next_version(1, &[0.2, 0.4], &[0.7, -0.1], 0.01, 0.001)
            .unwrap();
        assert!(matches!(
            encoder.commit_after_evidence(staged, |_, _| false),
            Err(EncoderError::EvidenceCommitRejected)
        ));
        assert_eq!(encoder.version(), 0);
        assert_eq!(encoder.digest(), digest);
    }

    #[test]
    fn evidence_callback_observes_old_encoder_version() {
        let mut encoder = encoder();
        let staged = encoder
            .prepare_next_version(1, &[0.2, 0.4], &[0.7, -0.1], 0.01, 0.001)
            .unwrap();
        let encoder_digest = encoder.digest().to_string();
        encoder
            .commit_after_evidence(staged, |version, digest| {
                assert_eq!(version, 0);
                assert_eq!(digest, encoder_digest.as_str());
                true
            })
            .unwrap();
        assert_eq!(encoder.version(), 1);
    }

    #[test]
    fn overflowing_parameter_update_fails_closed() {
        let encoder = PredictableEncoder::new(vec![vec![1.0e308]], 1.0).unwrap();
        assert!(matches!(
            encoder.prepare_next_version(1, &[f64::MAX], &[f64::MAX], 1.0, f64::MAX),
            Err(EncoderError::NonFiniteParameter)
        ));
    }

    #[test]
    fn sequence_must_increase() {
        let mut encoder = encoder();
        let staged = encoder
            .prepare_next_version(4, &[0.0, 0.0], &[1.0, 1.0], 0.1, 0.01)
            .unwrap();
        encoder.commit_after_evidence(staged, || true).unwrap();
        assert!(matches!(
            encoder.encode_pair(4, &[0.0, 0.0], &[1.0, 1.0]),
            Err(EncoderError::StaleTransaction)
        ));
    }
}
