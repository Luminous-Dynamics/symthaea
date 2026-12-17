// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
//! Sovereign proof attestation.
//!
//! This module signs a proof-verdict transcript using the repository's legacy
//! `pqcrypto_dilithium::dilithium5` implementation. The scheme identifier is
//! deliberately explicit: this module does NOT claim FIPS 204 ML-DSA-87
//! conformance or interoperability.
//!
//! Process attestation fails closed unless both public and secret key material
//! are explicitly configured and a challenge signature proves that they match.

use once_cell::sync::Lazy;
use parking_lot::Mutex;
use pqcrypto_dilithium::dilithium5;
use pqcrypto_traits::sign::{PublicKey as PQPublicKey, SignedMessage};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const ATTESTATION_PROTOCOL_VERSION: u32 = 2;
const SIGNATURE_SCHEME: &str = "dilithium5-legacy-pqcrypto-unverified-fips204";
const TRANSCRIPT_DOMAIN: &[u8] = b"luminous-symthaea-proof-attestation-v2";
const KEY_CHECK_CHALLENGE: &[u8] = b"symthaea-process-attestor-key-match-v1";

/// A signed attestation of an SMT verdict and its optional binary realization.
///
/// The embedded public key is included for portability, but is NOT a trust
/// anchor. Verifiers must supply the independently trusted expected public key.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProofAttestation {
    pub protocol_version: u32,
    pub signature_scheme: String,
    pub label: String,
    pub smtlib2_hash: [u8; 32],
    /// SHA-256 of the binary artifact, when one was supplied at signing time.
    pub binary_hash: Option<[u8; 32]>,
    pub verdict: String,
    pub signature: Vec<u8>,
    pub public_key: Vec<u8>,
}

pub struct SovereignAttestor {
    keys: DilithiumKeypair,
}

impl SovereignAttestor {
    /// Create an explicitly ephemeral attestor.
    ///
    /// The generated identity is not stable across process restarts. Do not use
    /// this constructor for durable identity unless the public key is securely
    /// registered and persisted by the caller.
    pub fn new() -> Self {
        Self {
            keys: DilithiumKeypair::generate(),
        }
    }

    /// Load a stable process attestor from explicit environment key material.
    ///
    /// Missing, partial, malformed, or mismatched key material is an error.
    /// There is deliberately no silent ephemeral-key fallback.
    pub fn from_env() -> Result<Self, String> {
        let public_hex = std::env::var("SYMTHAEA_ATTESTOR_PUBLIC_KEY_HEX")
            .map_err(|_| "SYMTHAEA_ATTESTOR_PUBLIC_KEY_HEX is not configured".to_string())?;
        let secret_hex = std::env::var("SYMTHAEA_ATTESTOR_SECRET_KEY_HEX")
            .map_err(|_| "SYMTHAEA_ATTESTOR_SECRET_KEY_HEX is not configured".to_string())?;

        let public = decode_hex(&public_hex)?;
        let secret = decode_hex(&secret_hex)?;
        let keys = DilithiumKeypair::from_bytes(public, secret)
            .map_err(|e| format!("invalid attestor key material: {e}"))?;

        // Length checks alone do not prove that the secret key corresponds to
        // the configured public key. Validate the pair before caching it.
        let challenge_signature = keys
            .sign(KEY_CHECK_CHALLENGE)
            .map_err(|e| format!("attestor key-pair self-test signing failed: {e}"))?;
        let matches = verify_signature(
            KEY_CHECK_CHALLENGE,
            &challenge_signature,
            keys.public_key(),
        )
        .map_err(|e| format!("attestor key-pair self-test verification failed: {e}"))?;
        if !matches {
            return Err("configured attestor public and secret keys do not match".to_string());
        }

        Ok(Self { keys })
    }

    /// Sign using the stable process identity.
    ///
    /// The first call loads explicitly configured key material. If it is absent
    /// or invalid, this returns an error and emits no attestation.
    pub fn attest_with_process_key(
        label: &str,
        smtlib2: &str,
        verdict: &str,
        binary_data: Option<&[u8]>,
    ) -> Result<ProofAttestation, String> {
        let mut process_attestor = PROCESS_ATTESTOR.lock();
        if process_attestor.is_none() {
            *process_attestor = Some(Self::from_env()?);
        }
        process_attestor
            .as_ref()
            .ok_or_else(|| "process attestor unavailable".to_string())?
            .attest(label, smtlib2, verdict, binary_data)
    }

    /// Sign a proof verdict and an optional binary realization.
    pub fn attest(
        &self,
        label: &str,
        smtlib2: &str,
        verdict: &str,
        binary_data: Option<&[u8]>,
    ) -> Result<ProofAttestation, String> {
        let smtlib2_hash: [u8; 32] = Sha256::digest(smtlib2.as_bytes()).into();
        let binary_hash = binary_data.map(|data| <[u8; 32]>::from(Sha256::digest(data)));

        let mut attestation = ProofAttestation {
            protocol_version: ATTESTATION_PROTOCOL_VERSION,
            signature_scheme: SIGNATURE_SCHEME.to_string(),
            label: label.to_string(),
            smtlib2_hash,
            binary_hash,
            verdict: verdict.to_string(),
            signature: Vec::new(),
            public_key: self.keys.public_key().to_vec(),
        };

        let message = signing_message(&attestation)?;
        attestation.signature = self
            .keys
            .sign(&message)
            .map_err(|e| format!("proof attestation signing failed: {e}"))?
            .to_vec();

        if attestation.signature.is_empty() {
            return Err("proof attestation signer returned an empty signature".to_string());
        }
        Ok(attestation)
    }

    /// Verify integrity and signer identity against an independently trusted
    /// public key. If the attestation binds a binary hash, the actual binary is
    /// mandatory; omitting it is not treated as successful verification.
    pub fn verify(
        attestation: &ProofAttestation,
        actual_binary: Option<&[u8]>,
        expected_public_key: &[u8],
    ) -> bool {
        if attestation.protocol_version != ATTESTATION_PROTOCOL_VERSION
            || attestation.signature_scheme != SIGNATURE_SCHEME
            || attestation.signature.is_empty()
            || expected_public_key.is_empty()
            || attestation.public_key != expected_public_key
        {
            return false;
        }

        match attestation.binary_hash {
            Some(expected_hash) => {
                let Some(binary) = actual_binary else {
                    return false;
                };
                let actual_hash: [u8; 32] = Sha256::digest(binary).into();
                if actual_hash != expected_hash {
                    tracing::error!(
                        "SUPPLY-CHAIN BREACH: attested binary hash does not match supplied artifact."
                    );
                    return false;
                }
            }
            None => {}
        }

        let Ok(message) = signing_message(attestation) else {
            return false;
        };
        verify_signature(&message, &attestation.signature, expected_public_key).unwrap_or(false)
    }
}

fn signing_message(attestation: &ProofAttestation) -> Result<Vec<u8>, String> {
    if attestation.label.is_empty() || attestation.verdict.is_empty() {
        return Err("attestation label and verdict must be non-empty".to_string());
    }
    if attestation.protocol_version != ATTESTATION_PROTOCOL_VERSION
        || attestation.signature_scheme != SIGNATURE_SCHEME
    {
        return Err("unsupported proof-attestation protocol or signature scheme".to_string());
    }

    let mut message = Vec::new();
    append_len_prefixed(&mut message, TRANSCRIPT_DOMAIN)?;
    append_len_prefixed(&mut message, &attestation.protocol_version.to_be_bytes())?;
    append_len_prefixed(&mut message, attestation.signature_scheme.as_bytes())?;
    append_len_prefixed(&mut message, attestation.label.as_bytes())?;
    append_len_prefixed(&mut message, &attestation.smtlib2_hash)?;
    match attestation.binary_hash {
        Some(hash) => {
            append_len_prefixed(&mut message, &[1])?;
            append_len_prefixed(&mut message, &hash)?;
        }
        None => append_len_prefixed(&mut message, &[0])?,
    }
    append_len_prefixed(&mut message, attestation.verdict.as_bytes())?;
    Ok(message)
}

fn append_len_prefixed(out: &mut Vec<u8>, field: &[u8]) -> Result<(), String> {
    let len = u32::try_from(field.len())
        .map_err(|_| "attestation transcript field exceeds u32 length".to_string())?;
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(field);
    Ok(())
}

fn decode_hex(input: &str) -> Result<Vec<u8>, String> {
    let cleaned = input.trim();
    if cleaned.len() % 2 != 0 {
        return Err("hex key material has an odd number of characters".to_string());
    }
    (0..cleaned.len())
        .step_by(2)
        .map(|idx| {
            u8::from_str_radix(&cleaned[idx..idx + 2], 16)
                .map_err(|_| "hex key material contains an invalid character".to_string())
        })
        .collect()
}

static PROCESS_ATTESTOR: Lazy<Mutex<Option<SovereignAttestor>>> =
    Lazy::new(|| Mutex::new(None));


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attestation_verifies_against_an_independent_trust_anchor() {
        let attestor = SovereignAttestor::new();
        let binary = b"reproducible compiled artifact";
        let attestation = attestor
            .attest("unit-test", "(set-logic QF_BV)", "Proven", Some(binary))
            .expect("test attestation should sign");

        assert!(SovereignAttestor::verify(
            &attestation,
            Some(binary),
            attestor.keys.public_key()
        ));

        let other = SovereignAttestor::new();
        assert!(!SovereignAttestor::verify(
            &attestation,
            Some(binary),
            other.keys.public_key()
        ));
    }

    #[test]
    fn binary_bound_attestation_rejects_missing_or_modified_artifact() {
        let attestor = SovereignAttestor::new();
        let binary = b"artifact-v1";
        let attestation = attestor
            .attest("unit-test", "(assert true)", "Proven", Some(binary))
            .expect("test attestation should sign");

        assert!(!SovereignAttestor::verify(
            &attestation,
            None,
            attestor.keys.public_key()
        ));
        assert!(!SovereignAttestor::verify(
            &attestation,
            Some(b"artifact-v2"),
            attestor.keys.public_key()
        ));
    }

    #[test]
    fn transcript_mutations_are_rejected() {
        let attestor = SovereignAttestor::new();
        let mut attestation = attestor
            .attest("unit-test", "(assert true)", "Proven", None)
            .expect("test attestation should sign");

        attestation.verdict = "NotProven".to_string();
        assert!(!SovereignAttestor::verify(
            &attestation,
            None,
            attestor.keys.public_key()
        ));
    }

    #[test]
    fn empty_trust_anchor_is_rejected() {
        let attestor = SovereignAttestor::new();
        let attestation = attestor
            .attest("unit-test", "(assert true)", "Proven", None)
            .expect("test attestation should sign");

        assert!(!SovereignAttestor::verify(&attestation, None, &[]));
    }
}
