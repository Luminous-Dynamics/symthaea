// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
//! Bounded subprocess supervision for NixWard.
//!
//! A timeout never implies that a command had no effect. The direct child is
//! asked to stop and reaped when possible, but the system state remains
//! unknown and must be reconciled before another mutation is issued.

use std::io;
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;
use tokio::task::{JoinError, JoinHandle};
use tokio::time::timeout;

/// Resource limits applied to each supervised direct child.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProcessLimits {
    /// Maximum time to wait for the direct child to exit.
    pub timeout: Duration,
    /// Maximum time allowed for kill/reap and pipe-drain completion.
    pub kill_grace: Duration,
    /// Maximum retained bytes for each output stream. Streams continue to be
    /// drained after this limit to avoid deadlocking a child on a full pipe.
    pub output_limit_bytes: usize,
}

impl Default for ProcessLimits {
    fn default() -> Self {
        Self {
            // NixOS builds can legitimately take many minutes; this is a
            // ceiling, not an interactive latency target.
            timeout: Duration::from_secs(30 * 60),
            kill_grace: Duration::from_secs(3),
            output_limit_bytes: 1024 * 1024,
        }
    }
}

/// Result of supervising one direct child process.
///
/// TimedOut and OutcomeUnknown must never be interpreted as proof that a
/// mutation did not happen. A child may have changed the system before it was
/// stopped, and descendants are not yet supervised as a process group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProcessOutcome {
    Exited {
        success: bool,
        exit_code: Option<i32>,
        stdout: String,
        stderr: String,
    },
    TimedOut {
        child_reaped: bool,
        stdout: String,
        stderr: String,
        capture_complete: bool,
        kill_error: Option<String>,
    },
    OutcomeUnknown {
        reason: String,
        child_reaped: bool,
        stdout: String,
        stderr: String,
        capture_complete: bool,
    },
    SpawnFailed {
        error: String,
    },
}

#[derive(Debug)]
struct CapturedBytes {
    bytes: Vec<u8>,
    truncated: bool,
}

impl CapturedBytes {
    fn into_text(self) -> String {
        let mut text = String::from_utf8_lossy(&self.bytes).into_owned();
        if self.truncated {
            text.push_str("\n[NixWard: output truncated at configured byte limit]");
        }
        text
    }
}

async fn read_capped<R>(mut reader: R, limit: usize) -> io::Result<CapturedBytes>
where
    R: AsyncRead + Unpin + Send + 'static,
{
    let mut retained = Vec::with_capacity(limit.min(64 * 1024));
    let mut truncated = false;
    let mut buffer = [0u8; 8192];

    loop {
        let read = reader.read(&mut buffer).await?;
        if read == 0 {
            break;
        }

        let available = limit.saturating_sub(retained.len());
        let keep = read.min(available);
        retained.extend_from_slice(&buffer[..keep]);
        truncated |= keep < read;
        // Deliberately continue reading and discarding after the cap.
    }

    Ok(CapturedBytes {
        bytes: retained,
        truncated,
    })
}

/// Owns a reader task and aborts it if the supervising future is cancelled.
struct AbortOnDropTask<T> {
    handle: Option<JoinHandle<T>>,
}

impl<T> AbortOnDropTask<T> {
    fn new(handle: JoinHandle<T>) -> Self {
        Self {
            handle: Some(handle),
        }
    }

    async fn join(&mut self) -> Result<T, JoinError> {
        self.handle
            .as_mut()
            .expect("reader task handle is present until joined")
            .await
    }

    async fn abort_and_join(&mut self) {
        if let Some(handle) = self.handle.as_mut() {
            handle.abort();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.await;
        }
    }
}

impl<T> Drop for AbortOnDropTask<T> {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.as_ref() {
            handle.abort();
        }
    }
}

async fn finish_capture(
    mut task: AbortOnDropTask<io::Result<CapturedBytes>>,
    grace: Duration,
) -> Option<String> {
    match timeout(grace, task.join()).await {
        Ok(Ok(Ok(output))) => Some(output.into_text()),
        _ => {
            task.abort_and_join().await;
            None
        }
    }
}

async fn finish_captures(
    stdout_task: AbortOnDropTask<io::Result<CapturedBytes>>,
    stderr_task: AbortOnDropTask<io::Result<CapturedBytes>>,
    grace: Duration,
) -> (String, String, bool) {
    let (stdout, stderr) = tokio::join!(
        finish_capture(stdout_task, grace),
        finish_capture(stderr_task, grace)
    );
    let complete = stdout.is_some() && stderr.is_some();
    (
        stdout.unwrap_or_default(),
        stderr.unwrap_or_default(),
        complete,
    )
}

async fn abort_captures(
    mut stdout_task: AbortOnDropTask<io::Result<CapturedBytes>>,
    mut stderr_task: AbortOnDropTask<io::Result<CapturedBytes>>,
) {
    tokio::join!(
        stdout_task.abort_and_join(),
        stderr_task.abort_and_join()
    );
}

/// Spawn and supervise a command without invoking a shell implicitly.
///
/// The caller supplies an executable and an argument vector. Output is
/// bounded independently for stdout and stderr, while both pipes are drained
/// concurrently. kill_on_drop(true) is a final direct-child safeguard if
/// this future is dropped; it is not a durable supervisor or process-group
/// containment mechanism.
pub async fn run_command(
    executable: &str,
    args: &[String],
    limits: ProcessLimits,
) -> ProcessOutcome {
    let timeout_limit = limits.timeout.max(Duration::from_millis(1));
    let grace = limits.kill_grace.max(Duration::from_millis(1));

    let mut command = Command::new(executable);
    command
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            return ProcessOutcome::SpawnFailed {
                error: error.to_string(),
            };
        }
    };

    let stdout = child.stdout.take().expect("stdout was configured as piped");
    let stderr = child.stderr.take().expect("stderr was configured as piped");
    let stdout_task = AbortOnDropTask::new(tokio::spawn(read_capped(
        stdout,
        limits.output_limit_bytes,
    )));
    let stderr_task = AbortOnDropTask::new(tokio::spawn(read_capped(
        stderr,
        limits.output_limit_bytes,
    )));

    match timeout(timeout_limit, child.wait()).await {
        Ok(Ok(status)) => {
            let (stdout, stderr, capture_complete) =
                finish_captures(stdout_task, stderr_task, grace).await;
            if !capture_complete {
                return ProcessOutcome::OutcomeUnknown {
                    reason: "direct child exited, but output pipes did not close within the drain grace; a descendant may still hold them open".to_string(),
                    child_reaped: true,
                    stdout,
                    stderr,
                    capture_complete: false,
                };
            }
            ProcessOutcome::Exited {
                success: status.success(),
                exit_code: status.code(),
                stdout,
                stderr,
            }
        }
        Ok(Err(wait_error)) => {
            let kill_error = child.start_kill().err().map(|error| error.to_string());
            let child_reaped = matches!(
                timeout(grace, child.wait()).await,
                Ok(Ok(_))
            );
            let (stdout, stderr, capture_complete) = if child_reaped {
                finish_captures(stdout_task, stderr_task, grace).await
            } else {
                abort_captures(stdout_task, stderr_task).await;
                (String::new(), String::new(), false)
            };
            ProcessOutcome::OutcomeUnknown {
                reason: format!(
                    "waiting for child failed: {wait_error}; kill_error={kill_error:?}"
                ),
                child_reaped,
                stdout,
                stderr,
                capture_complete,
            }
        }
        Err(_) => {
            let kill_error = child.start_kill().err().map(|error| error.to_string());
            let child_reaped = matches!(
                timeout(grace, child.wait()).await,
                Ok(Ok(_))
            );
            let (stdout, stderr, capture_complete) = if child_reaped {
                finish_captures(stdout_task, stderr_task, grace).await
            } else {
                abort_captures(stdout_task, stderr_task).await;
                (String::new(), String::new(), false)
            };
            ProcessOutcome::TimedOut {
                child_reaped,
                stdout,
                stderr,
                capture_complete,
                kill_error,
            }
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn limits(timeout: Duration) -> ProcessLimits {
        ProcessLimits {
            timeout,
            kill_grace: Duration::from_secs(2),
            output_limit_bytes: 2048,
        }
    }

    #[tokio::test]
    async fn output_is_capped_and_pipes_are_still_drained() {
        let outcome = run_command(
            "sh",
            &["-c".to_string(), "head -c 131072 /dev/zero".to_string()],
            limits(Duration::from_secs(5)),
        )
        .await;

        match outcome {
            ProcessOutcome::Exited {
                success,
                stdout,
                ..
            } => {
                assert!(success);
                assert!(stdout.contains("output truncated"));
                assert!(stdout.len() < 8192);
            }
            other => panic!("expected bounded successful exit, got {other:?}"),
        }
    }


    #[tokio::test]
    async fn stdout_and_stderr_are_both_capped_and_drained() {
        let outcome = run_command(
            "sh",
            &[
                "-c".to_string(),
                "head -c 32768 /dev/zero; head -c 32768 /dev/zero >&2".to_string(),
            ],
            limits(Duration::from_secs(5)),
        )
        .await;

        match outcome {
            ProcessOutcome::Exited {
                success,
                stdout,
                stderr,
                ..
            } => {
                assert!(success);
                assert!(stdout.contains("output truncated"));
                assert!(stderr.contains("output truncated"));
                assert!(stdout.len() < 8192);
                assert!(stderr.len() < 8192);
            }
            other => panic!("expected bounded successful exit, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn timeout_kills_and_reaps_direct_child_when_possible() {
        let outcome = run_command(
            "sh",
            &["-c".to_string(), "sleep 5".to_string()],
            limits(Duration::from_millis(100)),
        )
        .await;

        assert!(matches!(
            outcome,
            ProcessOutcome::TimedOut {
                child_reaped: true,
                ..
            }
        ));
    }

    #[tokio::test]
    async fn spawn_failure_is_not_reported_as_a_timeout() {
        let outcome = run_command(
            "/nixward-test-path-that-does-not-exist",
            &[],
            limits(Duration::from_secs(1)),
        )
        .await;

        assert!(matches!(outcome, ProcessOutcome::SpawnFailed { .. }));
    }
}
