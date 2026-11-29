// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
//! Bounded Unix-domain socket transport for signed approval receipts.
//!
//! The socket is only a transport. A successful receive is not authorization;
//! the daemon must verify the Ed25519 receipt against freshly recomputed target,
//! pre-state, command and diff bindings before dispatch.

use std::fs;
use std::io::{Read, Write};
use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::time::Duration;

use thiserror::Error;

use crate::approval::ApprovalReceipt;

/// Maximum JSON receipt frame size (16 KiB).
pub const MAX_APPROVAL_RECEIPT_BYTES: usize = 16 * 1024;

/// Maximum time spent reading a receipt after accepting a connection.
pub const APPROVAL_RECEIPT_READ_TIMEOUT: Duration = Duration::from_millis(250);

/// Unix socket listener for approval receipts.
pub struct ApprovalReceiptListener {
    listener: UnixListener,
    path: PathBuf,
}

impl std::fmt::Debug for ApprovalReceiptListener {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ApprovalReceiptListener")
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

impl ApprovalReceiptListener {
    /// Bind a receipt socket with owner/group read-write access (0660).
    ///
    /// The parent directory must already exist and be protected by the service
    /// manager. An existing path is removed only when it is a socket; symlinks
    /// and regular files are never unlinked or replaced.
    pub fn bind(path: impl Into<PathBuf>) -> Result<Self, ApprovalTransportError> {
        let path = path.into();
        if !path.is_absolute() {
            return Err(ApprovalTransportError::RelativeSocketPath);
        }

        match fs::symlink_metadata(&path) {
            Ok(metadata) if metadata.file_type().is_socket() => fs::remove_file(&path)?,
            Ok(_) => return Err(ApprovalTransportError::UnsafeSocketPath),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(ApprovalTransportError::Io(error)),
        }

        let listener = UnixListener::bind(&path)?;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o660))?;
        listener.set_nonblocking(true)?;

        Ok(Self { listener, path })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Accept at most one receipt without blocking the daemon loop.
    ///
    /// Once accepted, the stream has a bounded read timeout and a hard message
    /// size limit. Invalid frames are rejected as transport errors and never
    /// returned to the caller as receipts.
    pub fn try_receive(&self) -> Result<Option<ApprovalReceipt>, ApprovalTransportError> {
        let (mut stream, _) = match self.listener.accept() {
            Ok(connection) => connection,
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => return Ok(None),
            Err(error) => return Err(ApprovalTransportError::Io(error)),
        };
        stream.set_read_timeout(Some(APPROVAL_RECEIPT_READ_TIMEOUT))?;

        let mut length = [0_u8; 4];
        stream.read_exact(&mut length)?;
        let length = u32::from_be_bytes(length) as usize;
        if length == 0 || length > MAX_APPROVAL_RECEIPT_BYTES {
            return Err(ApprovalTransportError::InvalidFrameLength(length));
        }

        let mut payload = vec![0_u8; length];
        stream.read_exact(&mut payload)?;
        let receipt = serde_json::from_slice(&payload)?;
        Ok(Some(receipt))
    }
}

impl Drop for ApprovalReceiptListener {
    fn drop(&mut self) {
        // Remove only the socket we created. If an attacker or administrator
        // replaced it with a non-socket path, leave that path untouched.
        if let Ok(metadata) = fs::symlink_metadata(&self.path) {
            if metadata.file_type().is_socket() {
                let _ = fs::remove_file(&self.path);
            }
        }
    }
}

/// Send one signed receipt to the daemon using a length-prefixed JSON frame.
pub fn send_approval_receipt(
    path: impl AsRef<Path>,
    receipt: &ApprovalReceipt,
) -> Result<(), ApprovalTransportError> {
    let payload = serde_json::to_vec(receipt)?;
    if payload.is_empty() || payload.len() > MAX_APPROVAL_RECEIPT_BYTES {
        return Err(ApprovalTransportError::InvalidFrameLength(payload.len()));
    }

    let mut stream = UnixStream::connect(path)?;
    stream.set_write_timeout(Some(APPROVAL_RECEIPT_READ_TIMEOUT))?;
    stream.write_all(&(payload.len() as u32).to_be_bytes())?;
    stream.write_all(&payload)?;
    stream.flush()?;
    Ok(())
}

#[derive(Debug, Error)]
pub enum ApprovalTransportError {
    #[error("approval socket path must be absolute")]
    RelativeSocketPath,
    #[error("refusing to replace a non-socket approval path")]
    UnsafeSocketPath,
    #[error("invalid approval receipt frame length {0}")]
    InvalidFrameLength(usize),
    #[error("approval receipt transport I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("approval receipt JSON is invalid: {0}")]
    Json(#[from] serde_json::Error),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::approval::{ApprovalBinding, ApprovalEffectClass, ApprovalSigner};

    fn receipt() -> ApprovalReceipt {
        let signer = ApprovalSigner::from_bytes([23_u8; 32]);
        let binding = ApprovalBinding {
            command_digest: blake3::hash(b"command").to_hex().to_string(),
            target_identity_digest: blake3::hash(b"target").to_hex().to_string(),
            pre_state_digest: blake3::hash(b"pre-state").to_hex().to_string(),
            proposed_diff_digest: blake3::hash(b"diff").to_hex().to_string(),
            effect_class: ApprovalEffectClass::SystemCritical,
        };
        signer.issue(&binding, 1_000, 60).unwrap()
    }

    #[test]
    fn socket_round_trip_preserves_signed_receipt() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("approval.sock");
        let listener = ApprovalReceiptListener::bind(&path).unwrap();
        let expected = receipt();
        let client_receipt = expected.clone();
        let client_path = path.clone();

        let client = std::thread::spawn(move || {
            send_approval_receipt(client_path, &client_receipt).unwrap();
        });

        let mut received = None;
        for _ in 0..100 {
            match listener.try_receive() {
                Ok(Some(receipt)) => {
                    received = Some(receipt);
                    break;
                }
                Ok(None) => std::thread::sleep(Duration::from_millis(5)),
                Err(error) => panic!("receipt receive failed: {error}"),
            }
        }
        client.join().unwrap();
        assert_eq!(received, Some(expected));
    }

    #[test]
    fn bind_refuses_to_replace_regular_files_and_symlinks() {
        let directory = tempfile::tempdir().unwrap();
        let regular = directory.path().join("regular");
        fs::write(&regular, "keep").unwrap();
        assert!(matches!(
            ApprovalReceiptListener::bind(&regular),
            Err(ApprovalTransportError::UnsafeSocketPath)
        ));
        assert_eq!(fs::read_to_string(&regular).unwrap(), "keep");

        let target = directory.path().join("target");
        fs::write(&target, "keep").unwrap();
        let link = directory.path().join("link");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert!(matches!(
            ApprovalReceiptListener::bind(&link),
            Err(ApprovalTransportError::UnsafeSocketPath)
        ));
        assert_eq!(fs::read_to_string(&target).unwrap(), "keep");
    }

    #[test]
    fn receipt_socket_permissions_are_owner_group_only() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("approval.sock");
        let _listener = ApprovalReceiptListener::bind(&path).unwrap();
        let metadata = fs::metadata(&path).unwrap();
        assert_eq!(metadata.permissions().mode() & 0o777, 0o660);
    }
}
