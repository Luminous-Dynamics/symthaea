// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
//! Signed, target-bound operator approval receipts.
//!
//! This module proves that an authorized signer approved an exact request.
//! It does not decide whether a command is safe. Context digests must be
//! produced from trusted, current target observations.

use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use crate::action::executor::{NixOSCommand, SafetyLevel};

pub const APPROVAL_RECEIPT_VERSION: u32 = 1;
pub const DEFAULT_MAX_APPROVAL_TTL_SECS: u64 = 300;
pub const MAX_FUTURE_CLOCK_SKEW_SECS: u64 = 30;
const SIGNING_DOMAIN: &[u8] = b"LUMINOUS-DYNAMICS/NIXWARD-APPROVAL/V1\0";

/// Risk/effect class approved by the operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalEffectClass {
    ReadOnly,
    UserModify,
    SystemModify,
    SystemCritical,
    Destructive,
}

impl From<SafetyLevel> for ApprovalEffectClass {
    fn from(value: SafetyLevel) -> Self {
        match value {
            SafetyLevel::ReadOnly => Self::ReadOnly,
            SafetyLevel::UserModify => Self::UserModify,
            SafetyLevel::SystemModify => Self::SystemModify,
            SafetyLevel::SystemCritical => Self::SystemCritical,
            SafetyLevel::Destructive => Self::Destructive,
        }
    }
}

/// Exact operation and host-state context approved by the operator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApprovalBinding {
    /// Unique daemon-issued request ID; prevents receipt substitution between
    /// otherwise-identical approval requests.
    pub request_id: String,
    pub command_digest: String,
    pub target_identity_digest: String,
    pub pre_state_digest: String,
    pub proposed_diff_digest: String,
    pub effect_class: ApprovalEffectClass,
}

impl ApprovalBinding {
    /// Digest a typed command/argument structure, not a terminal display string.
    pub fn command_digest<T: Serialize>(command: &T) -> Result<String, ApprovalError> {
        let bytes = serde_json::to_vec(command)?;
        Ok(blake3::hash(&bytes).to_hex().to_string())
    }

    fn validate(&self) -> Result<(), ApprovalError> {
        if self.request_id.is_empty() || self.request_id.len() > 128 {
            return Err(ApprovalError::InvalidRequestId);
        }
        validate_digest("command_digest", &self.command_digest)?;
        validate_digest("target_identity_digest", &self.target_identity_digest)?;
        validate_digest("pre_state_digest", &self.pre_state_digest)?;
        validate_digest("proposed_diff_digest", &self.proposed_diff_digest)?;
        Ok(())
    }
}

/// Signed claims. Every field is covered by the Ed25519 signature.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApprovalClaims {
    pub version: u32,
    pub request_id: String,
    pub command_digest: String,
    pub target_identity_digest: String,
    pub pre_state_digest: String,
    pub proposed_diff_digest: String,
    pub effect_class: ApprovalEffectClass,
    /// 128-bit cryptographically random, single-use nonce (lowercase hex).
    pub nonce: String,
    pub issued_at_unix: u64,
    pub expires_at_unix: u64,
}

/// Serializable operator approval receipt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApprovalReceipt {
    pub claims: ApprovalClaims,
    /// 64-byte Ed25519 signature, lowercase hex.
    pub signature_hex: String,
}

impl ApprovalReceipt {
    /// Stable digest identifying this exact receipt.
    pub fn receipt_digest(&self) -> Result<String, ApprovalError> {
        let payload = signing_payload(&self.claims)?;
        let signature = decode_hex::<64>(&self.signature_hex)?;
        let mut bytes = Vec::with_capacity(payload.len() + signature.len());
        bytes.extend_from_slice(&payload);
        bytes.extend_from_slice(&signature);
        Ok(blake3::hash(&bytes).to_hex().to_string())
    }
}

/// Operator-side signing key. Never serialize or log its private bytes.
pub struct ApprovalSigner {
    key: SigningKey,
}

impl std::fmt::Debug for ApprovalSigner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ApprovalSigner")
            .field("public_key", &hex_encode(&self.key.verifying_key().to_bytes()))
            .finish_non_exhaustive()
    }
}

impl ApprovalSigner {
    /// Load a signer from 32 bytes of private key material.
    pub fn from_bytes(mut secret: [u8; 32]) -> Self {
        let key = SigningKey::from_bytes(&secret);
        secret.fill(0);
        Self { key }
    }

    /// Generate a new key using the operating-system random source.
    pub fn generate() -> Result<Self, ApprovalError> {
        let mut secret = [0_u8; 32];
        getrandom::getrandom(&mut secret)
            .map_err(|error| ApprovalError::RandomSource(error.to_string()))?;
        Ok(Self::from_bytes(secret))
    }

    /// Load a private signing key from an owner-only regular file.
    ///
    /// Symlinks, non-regular files, group/world permissions and wrong-length
    /// key material are rejected. The file must contain exactly 32 raw bytes.
    pub fn load_from_file(path: impl AsRef<Path>) -> Result<Self, ApprovalError> {
        let path = path.as_ref();
        let metadata = fs::symlink_metadata(path)?;
        if metadata.file_type().is_symlink() || !metadata.is_file() {
            return Err(ApprovalError::InsecureSignerKeyFile);
        }
        #[cfg(unix)]
        if metadata.mode() & 0o077 != 0 {
            return Err(ApprovalError::InsecureSignerKeyFile);
        }

        let bytes = fs::read(path)?;
        if bytes.len() != 32 {
            return Err(ApprovalError::InvalidSecretKeyLength);
        }
        let mut secret = [0_u8; 32];
        secret.copy_from_slice(&bytes);
        let signer = Self::from_bytes(secret);
        Ok(signer)
    }

    /// Generate and persist a private key using create-new semantics and 0600.
    /// Existing files (including symlinks) are never overwritten.
    pub fn generate_to_file(path: impl AsRef<Path>) -> Result<[u8; 32], ApprovalError> {
        let path = path.as_ref();
        let mut secret = [0_u8; 32];
        getrandom::getrandom(&mut secret)
            .map_err(|error| ApprovalError::RandomSource(error.to_string()))?;

        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        options.mode(0o600);
        let result = (|| -> Result<(), ApprovalError> {
            let mut file = options.open(path)?;
            file.write_all(&secret)?;
            file.sync_all()?;
            if let Some(parent) = path.parent() {
                File::open(parent)?.sync_all()?;
            }
            Ok(())
        })();
        if let Err(error) = result {
            secret.fill(0);
            return Err(error);
        }

        let signer = Self::from_bytes(secret);
        let public = signer.verifying_key_bytes();
        secret.fill(0);
        Ok(public)
    }

    /// Public key bytes to provision at the verifier.
    pub fn verifying_key_bytes(&self) -> [u8; 32] {
        self.key.verifying_key().to_bytes()
    }

    /// Sign an exact binding with a unique random nonce and bounded expiry.
    pub fn issue(
        &self,
        binding: &ApprovalBinding,
        now_unix: u64,
        ttl_secs: u64,
    ) -> Result<ApprovalReceipt, ApprovalError> {
        binding.validate()?;
        if ttl_secs == 0 {
            return Err(ApprovalError::InvalidValidityWindow);
        }
        let expires_at_unix = now_unix
            .checked_add(ttl_secs)
            .ok_or(ApprovalError::InvalidValidityWindow)?;
        let mut nonce = [0_u8; 16];
        getrandom::getrandom(&mut nonce)
            .map_err(|error| ApprovalError::RandomSource(error.to_string()))?;

        let claims = ApprovalClaims {
            version: APPROVAL_RECEIPT_VERSION,
            request_id: binding.request_id.clone(),
            command_digest: binding.command_digest.clone(),
            target_identity_digest: binding.target_identity_digest.clone(),
            pre_state_digest: binding.pre_state_digest.clone(),
            proposed_diff_digest: binding.proposed_diff_digest.clone(),
            effect_class: binding.effect_class,
            nonce: hex_encode(&nonce),
            issued_at_unix: now_unix,
            expires_at_unix,
        };
        let signature = self.key.sign(&signing_payload(&claims)?);
        Ok(ApprovalReceipt {
            claims,
            signature_hex: hex_encode(&signature.to_bytes()),
        })
    }
}

/// Verifier-side public key plus durable private nonce ledger.
#[derive(Debug, Clone)]
pub struct ApprovalVerifier {
    key: VerifyingKey,
    nonce_ledger: PathBuf,
    max_ttl_secs: u64,
}

impl ApprovalVerifier {
    /// Construct a verifier from a lowercase hex-encoded Ed25519 public key.
    pub fn from_hex(
        public_key_hex: &str,
        nonce_ledger: impl Into<PathBuf>,
        max_ttl_secs: u64,
    ) -> Result<Self, ApprovalError> {
        let public_key = decode_hex::<32>(public_key_hex)?;
        Self::new(public_key, nonce_ledger, max_ttl_secs)
    }

    /// Construct a verifier. The ledger is created on first use and must be
    /// private to the trusted daemon account (directory mode 0700).
    pub fn new(
        public_key: [u8; 32],
        nonce_ledger: impl Into<PathBuf>,
        max_ttl_secs: u64,
    ) -> Result<Self, ApprovalError> {
        if max_ttl_secs == 0 {
            return Err(ApprovalError::InvalidVerifierTtl);
        }
        let key = VerifyingKey::from_bytes(&public_key)
            .map_err(|_| ApprovalError::InvalidPublicKey)?;
        Ok(Self {
            key,
            nonce_ledger: nonce_ledger.into(),
            max_ttl_secs,
        })
    }

    /// Verify signature, freshness and exact context, then atomically consume
    /// the nonce. The returned token is opaque and cannot be constructed by
    /// callers; successful verification therefore cannot be replayed.
    pub fn verify_and_consume(
        &self,
        receipt: &ApprovalReceipt,
        expected: &ApprovalBinding,
        now_unix: u64,
    ) -> Result<VerifiedApproval, ApprovalError> {
        expected.validate()?;
        let claims = &receipt.claims;

        if claims.version != APPROVAL_RECEIPT_VERSION {
            return Err(ApprovalError::UnsupportedVersion(claims.version));
        }
        if claims.request_id != expected.request_id {
            return Err(ApprovalError::RequestIdMismatch);
        }
        validate_digest("command_digest", &claims.command_digest)?;
        validate_digest("target_identity_digest", &claims.target_identity_digest)?;
        validate_digest("pre_state_digest", &claims.pre_state_digest)?;
        validate_digest("proposed_diff_digest", &claims.proposed_diff_digest)?;
        validate_nonce(&claims.nonce)?;

        if claims.expires_at_unix <= claims.issued_at_unix {
            return Err(ApprovalError::InvalidValidityWindow);
        }
        if claims.expires_at_unix - claims.issued_at_unix > self.max_ttl_secs {
            return Err(ApprovalError::ValidityWindowTooLong);
        }
        if claims.issued_at_unix > now_unix.saturating_add(MAX_FUTURE_CLOCK_SKEW_SECS) {
            return Err(ApprovalError::IssuedInFuture);
        }
        if now_unix >= claims.expires_at_unix {
            return Err(ApprovalError::Expired);
        }

        let signature = Signature::from_bytes(&decode_hex::<64>(&receipt.signature_hex)?);
        self.key
            .verify_strict(&signing_payload(claims)?, &signature)
            .map_err(|_| ApprovalError::InvalidSignature)?;

        if claims.command_digest != expected.command_digest {
            return Err(ApprovalError::CommandMismatch);
        }
        if claims.target_identity_digest != expected.target_identity_digest {
            return Err(ApprovalError::TargetMismatch);
        }
        if claims.pre_state_digest != expected.pre_state_digest {
            return Err(ApprovalError::PreStateMismatch);
        }
        if claims.proposed_diff_digest != expected.proposed_diff_digest {
            return Err(ApprovalError::DiffMismatch);
        }
        if claims.effect_class != expected.effect_class {
            return Err(ApprovalError::EffectMismatch);
        }

        let receipt_digest = receipt.receipt_digest()?;
        consume_nonce(&self.nonce_ledger, &claims.nonce, &receipt_digest, now_unix)?;
        Ok(VerifiedApproval {
            receipt_digest,
            claims: claims.clone(),
        })
    }
}

/// Opaque proof that a signed receipt was valid and its nonce was consumed.
/// This type has no public constructor and is deliberately not Clone.
pub struct VerifiedApproval {
    receipt_digest: String,
    claims: ApprovalClaims,
}

impl std::fmt::Debug for VerifiedApproval {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VerifiedApproval")
            .field("receipt_digest", &self.receipt_digest)
            .field("nonce", &self.claims.nonce)
            .finish_non_exhaustive()
    }
}

impl VerifiedApproval {
    pub fn receipt_digest(&self) -> &str {
        &self.receipt_digest
    }

    pub fn claims(&self) -> &ApprovalClaims {
        &self.claims
    }
}

#[derive(Debug, Error)]
pub enum ApprovalError {
    #[error("approval receipt serialization failed: {0}")]
    Serialize(#[from] serde_json::Error),
    #[error("OS random source failed: {0}")]
    RandomSource(String),
    #[error("invalid Ed25519 public key")]
    InvalidPublicKey,
    #[error("private signing-key file must be a regular, owner-only file")]
    InsecureSignerKeyFile,
    #[error("private signing-key file must contain exactly 32 bytes")]
    InvalidSecretKeyLength,
    #[error("unsupported approval receipt version {0}")]
    UnsupportedVersion(u32),
    #[error("invalid digest encoding for {0}")]
    InvalidDigest(&'static str),
    #[error("invalid nonce encoding")]
    InvalidNonce,
    #[error("invalid signature encoding")]
    InvalidSignatureEncoding,
    #[error("approval signature verification failed")]
    InvalidSignature,
    #[error("approval request ID does not match the pending request")]
    RequestIdMismatch,
    #[error("approval request ID is invalid")]
    InvalidRequestId,
    #[error("approval command digest does not match the pending command")]
    CommandMismatch,
    #[error("approval target identity does not match the current target")]
    TargetMismatch,
    #[error("approval pre-state digest does not match the observed state")]
    PreStateMismatch,
    #[error("approval proposed-diff digest does not match the current diff")]
    DiffMismatch,
    #[error("approval effect class does not match the requested action")]
    EffectMismatch,
    #[error("approval receipt was issued too far in the future")]
    IssuedInFuture,
    #[error("approval receipt has expired")]
    Expired,
    #[error("approval receipt validity window is invalid")]
    InvalidValidityWindow,
    #[error("approval receipt validity window exceeds verifier policy")]
    ValidityWindowTooLong,
    #[error("verifier maximum TTL must be non-zero")]
    InvalidVerifierTtl,
    #[error("nonce ledger directory is not private or is a symlink")]
    InsecureNonceLedger,
    #[error("approval receipt nonce has already been consumed")]
    Replay,
    #[error("nonce ledger I/O failed: {0}")]
    Io(#[from] std::io::Error),
}

fn signing_payload(claims: &ApprovalClaims) -> Result<Vec<u8>, ApprovalError> {
    let json = serde_json::to_vec(claims)?;
    let mut payload = Vec::with_capacity(SIGNING_DOMAIN.len() + json.len());
    payload.extend_from_slice(SIGNING_DOMAIN);
    payload.extend_from_slice(&json);
    Ok(payload)
}

fn validate_digest(name: &'static str, value: &str) -> Result<(), ApprovalError> {
    if value.len() != 64
        || !value.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(ApprovalError::InvalidDigest(name));
    }
    Ok(())
}

fn validate_nonce(value: &str) -> Result<(), ApprovalError> {
    if value.len() != 32
        || !value.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(ApprovalError::InvalidNonce);
    }
    Ok(())
}

fn decode_hex<const N: usize>(value: &str) -> Result<[u8; N], ApprovalError> {
    if value.len() != N * 2 {
        return Err(ApprovalError::InvalidSignatureEncoding);
    }
    let mut bytes = [0_u8; N];
    for (index, pair) in value.as_bytes().chunks_exact(2).enumerate() {
        let high = hex_nibble(pair[0]).ok_or(ApprovalError::InvalidSignatureEncoding)?;
        let low = hex_nibble(pair[1]).ok_or(ApprovalError::InvalidSignatureEncoding)?;
        bytes[index] = (high << 4) | low;
    }
    Ok(bytes)
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        _ => None,
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut result = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        result.push(HEX[(byte >> 4) as usize] as char);
        result.push(HEX[(byte & 0x0f) as usize] as char);
    }
    result
}

fn consume_nonce(
    ledger: &Path,
    nonce: &str,
    receipt_digest: &str,
    consumed_at_unix: u64,
) -> Result<(), ApprovalError> {
    validate_nonce(nonce)?;
    if !ledger.exists() {
        if let Some(parent) = ledger.parent().filter(|path| !path.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        let mut builder = DirBuilder::new();
        #[cfg(unix)]
        builder.mode(0o700);
        match builder.create(ledger) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(ApprovalError::Io(error)),
        }
    }

    let metadata = fs::symlink_metadata(ledger)?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(ApprovalError::InsecureNonceLedger);
    }
    #[cfg(unix)]
    if metadata.mode() & 0o077 != 0 {
        return Err(ApprovalError::InsecureNonceLedger);
    }

    let ledger = fs::canonicalize(ledger)?;
    let path = ledger.join(format!("nonce-{nonce}.json"));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    options.mode(0o600);

    let mut file = match options.open(&path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            return Err(ApprovalError::Replay);
        }
        Err(error) => return Err(ApprovalError::Io(error)),
    };

    let record = serde_json::json!({
        "version": APPROVAL_RECEIPT_VERSION,
        "nonce": nonce,
        "receipt_digest": receipt_digest,
        "consumed_at_unix": consumed_at_unix,
    });
    file.write_all(&serde_json::to_vec(&record)?)?;
    file.sync_all()?;
    File::open(&ledger)?.sync_all()?;
    Ok(())
}

#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn binding() -> ApprovalBinding {
        ApprovalBinding {
            request_id: "request-001".into(),
            command_digest: blake3::hash(b"typed command").to_hex().to_string(),
            target_identity_digest: blake3::hash(b"target identity").to_hex().to_string(),
            pre_state_digest: blake3::hash(b"pre-state").to_hex().to_string(),
            proposed_diff_digest: blake3::hash(b"proposed diff").to_hex().to_string(),
            effect_class: ApprovalEffectClass::SystemCritical,
        }
    }

    fn signer() -> ApprovalSigner {
        ApprovalSigner::from_bytes([7_u8; 32])
    }

    fn verifier(dir: &TempDir, signer: &ApprovalSigner) -> ApprovalVerifier {
        ApprovalVerifier::new(
            signer.verifying_key_bytes(),
            dir.path().join("nonce-ledger"),
            DEFAULT_MAX_APPROVAL_TTL_SECS,
        )
        .expect("valid verifier")
    }

    fn receipt(signer: &ApprovalSigner, binding: &ApprovalBinding) -> ApprovalReceipt {
        signer.issue(binding, 1_000, 60).expect("valid receipt")
    }


    #[test]
    fn typed_nixos_command_digest_tracks_structured_arguments_and_effect_class() {
        let first = NixOSCommand::Custom {
            command: "systemctl".into(),
            args: vec!["restart".into(), "sshd.service".into()],
            safety_level: SafetyLevel::SystemCritical,
        };
        let changed = NixOSCommand::Custom {
            command: "systemctl".into(),
            args: vec!["restart".into(), "nginx.service".into()],
            safety_level: SafetyLevel::SystemCritical,
        };

        let first_digest = ApprovalBinding::command_digest(&first).unwrap();
        let changed_digest = ApprovalBinding::command_digest(&changed).unwrap();
        assert_ne!(first_digest, changed_digest);
        assert_eq!(
            ApprovalEffectClass::from(first.safety_level()),
            ApprovalEffectClass::SystemCritical
        );
    }

    #[test]
    fn valid_receipt_verifies_once_and_replay_is_rejected() {
        let signer = signer();
        let dir = TempDir::new().unwrap();
        let verifier = verifier(&dir, &signer);
        let binding = binding();
        let receipt = receipt(&signer, &binding);

        let verified = verifier
            .verify_and_consume(&receipt, &binding, 1_010)
            .expect("receipt should verify");
        assert_eq!(verified.claims().command_digest, binding.command_digest);
        assert_eq!(verified.receipt_digest(), receipt.receipt_digest().unwrap());

        assert!(matches!(
            verifier.verify_and_consume(&receipt, &binding, 1_011),
            Err(ApprovalError::Replay)
        ));
    }

    #[test]
    fn signed_receipt_is_bound_to_every_context_field() {
        let signer = signer();
        let dir = TempDir::new().unwrap();
        let verifier = verifier(&dir, &signer);
        let binding = binding();
        let receipt = receipt(&signer, &binding);

        let mut changed = binding.clone();
        changed.request_id = "different-request".into();
        assert!(matches!(
            verifier.verify_and_consume(&receipt, &changed, 1_010),
            Err(ApprovalError::RequestIdMismatch)
        ));

        let mut changed = binding.clone();
        changed.command_digest = blake3::hash(b"different command").to_hex().to_string();
        assert!(matches!(
            verifier.verify_and_consume(&receipt, &changed, 1_010),
            Err(ApprovalError::CommandMismatch)
        ));

        let mut changed = binding.clone();
        changed.target_identity_digest = blake3::hash(b"different target").to_hex().to_string();
        assert!(matches!(
            verifier.verify_and_consume(&receipt, &changed, 1_010),
            Err(ApprovalError::TargetMismatch)
        ));

        let mut changed = binding.clone();
        changed.pre_state_digest = blake3::hash(b"different pre-state").to_hex().to_string();
        assert!(matches!(
            verifier.verify_and_consume(&receipt, &changed, 1_010),
            Err(ApprovalError::PreStateMismatch)
        ));

        let mut changed = binding.clone();
        changed.proposed_diff_digest = blake3::hash(b"different diff").to_hex().to_string();
        assert!(matches!(
            verifier.verify_and_consume(&receipt, &changed, 1_010),
            Err(ApprovalError::DiffMismatch)
        ));

        let mut changed = binding.clone();
        changed.effect_class = ApprovalEffectClass::Destructive;
        assert!(matches!(
            verifier.verify_and_consume(&receipt, &changed, 1_010),
            Err(ApprovalError::EffectMismatch)
        ));
    }

    #[test]
    fn tampered_claims_fail_signature_verification() {
        let signer = signer();
        let dir = TempDir::new().unwrap();
        let verifier = verifier(&dir, &signer);
        let binding = binding();
        let mut receipt = receipt(&signer, &binding);
        receipt.claims.target_identity_digest = blake3::hash(b"tampered target").to_hex().to_string();

        assert!(matches!(
            verifier.verify_and_consume(&receipt, &binding, 1_010),
            Err(ApprovalError::InvalidSignature)
        ));
    }

    #[test]
    fn expired_future_and_excessively_long_receipts_are_rejected() {
        let signer = signer();
        let dir = TempDir::new().unwrap();
        let verifier = verifier(&dir, &signer);
        let binding = binding();

        let expired = signer.issue(&binding, 900, 10).unwrap();
        assert!(matches!(
            verifier.verify_and_consume(&expired, &binding, 1_000),
            Err(ApprovalError::Expired)
        ));

        let future = signer.issue(&binding, 1_100, 20).unwrap();
        assert!(matches!(
            verifier.verify_and_consume(&future, &binding, 1_000),
            Err(ApprovalError::IssuedInFuture)
        ));

        let too_long = signer.issue(&binding, 1_000, DEFAULT_MAX_APPROVAL_TTL_SECS + 1).unwrap();
        assert!(matches!(
            verifier.verify_and_consume(&too_long, &binding, 1_001),
            Err(ApprovalError::ValidityWindowTooLong)
        ));
    }


    #[test]
    fn concurrent_replay_attempts_consume_the_nonce_exactly_once() {
        let signer = signer();
        let dir = TempDir::new().unwrap();
        let verifier = verifier(&dir, &signer);
        let binding = binding();
        let receipt = receipt(&signer, &binding);

        let verifier_a = verifier.clone();
        let verifier_b = verifier.clone();
        let binding_a = binding.clone();
        let binding_b = binding.clone();
        let receipt_a = receipt.clone();
        let receipt_b = receipt.clone();

        let a = std::thread::spawn(move || {
            verifier_a.verify_and_consume(&receipt_a, &binding_a, 1_010)
        });
        let b = std::thread::spawn(move || {
            verifier_b.verify_and_consume(&receipt_b, &binding_b, 1_010)
        });

        let results = [a.join().unwrap(), b.join().unwrap()];
        assert_eq!(results.iter().filter(|result| result.is_ok()).count(), 1);
        assert_eq!(
            results
                .iter()
                .filter(|result| matches!(result, Err(ApprovalError::Replay)))
                .count(),
            1
        );
    }

    #[test]
    fn signer_key_constructor_erases_the_caller_buffer_copy() {
        // API-level sanity test: public key derived from the supplied key is
        // stable; the constructor implementation zeroes its owned input.
        let signer = ApprovalSigner::from_bytes([9_u8; 32]);
        assert_ne!(signer.verifying_key_bytes(), [0_u8; 32]);
    }

    #[test]
    fn insecure_nonce_ledger_is_rejected() {
        let signer = signer();
        let dir = TempDir::new().unwrap();
        let ledger = dir.path().join("shared-ledger");
        fs::create_dir_all(&ledger).unwrap();
        fs::set_permissions(&ledger, fs::Permissions::from_mode(0o755)).unwrap();
        let verifier = ApprovalVerifier::new(
            signer.verifying_key_bytes(),
            ledger,
            DEFAULT_MAX_APPROVAL_TTL_SECS,
        )
        .unwrap();

        let binding = binding();
        let receipt = receipt(&signer, &binding);
        assert!(matches!(
            verifier.verify_and_consume(&receipt, &binding, 1_010),
            Err(ApprovalError::InsecureNonceLedger)
        ));
    }
}
