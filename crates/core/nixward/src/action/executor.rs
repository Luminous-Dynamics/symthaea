// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
//! NixOS-Specific Action Patterns
//!
//! Provides NixOS-aware action execution with:
//! - Generation-based rollback support
//! - Φ-gated confirmation for dangerous operations
//! - Command classification and safety scoring
//! - JSON output mode for structured results

use crate::approval::{ApprovalBinding, ApprovalEffectClass, VerifiedApproval};
use crate::traits::{ActionType, ConsciousnessThresholds, PhiAwareScoring};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use super::process_supervision::{run_command, ProcessLimits, ProcessOutcome};
use tracing::{info, warn};

/// NixOS-specific commands with structured parameters
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum NixOSCommand {
    /// nixos-rebuild switch (system-wide change)
    RebuildSwitch {
        flake: Option<String>,
        extra_args: Vec<String>,
    },
    /// nixos-rebuild test (temporary, no boot entry)
    RebuildTest {
        flake: Option<String>,
        extra_args: Vec<String>,
    },
    /// nixos-rebuild boot (next reboot only)
    RebuildBoot {
        flake: Option<String>,
        extra_args: Vec<String>,
    },
    /// nix-env -i (user package install)
    EnvInstall { packages: Vec<String> },
    /// nix-env -e (user package remove)
    EnvRemove { packages: Vec<String> },
    /// nix-env --rollback (user profile rollback)
    EnvRollback,
    /// nix search (package search)
    Search { query: String, json: bool },
    /// nix-channel operations
    Channel { operation: ChannelOperation },
    /// nix flake operations
    Flake { operation: FlakeOperation },
    /// home-manager switch
    HomeManagerSwitch { flake: Option<String> },
    /// nix-collect-garbage
    CollectGarbage {
        older_than_days: Option<u32>,
        delete_all: bool,
    },
    /// Custom command with safety classification
    Custom {
        command: String,
        args: Vec<String>,
        /// Legacy serialized hint only. It is deliberately ignored by
        /// authorization logic; arbitrary subprocesses are always destructive.
        safety_level: SafetyLevel,
    },
}

/// Channel operations
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ChannelOperation {
    Update { channel: Option<String> },
    Add { url: String, name: String },
    Remove { name: String },
    List,
}

/// Flake operations
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum FlakeOperation {
    Update { inputs: Vec<String> },
    Lock { inputs: Vec<String> },
    Show,
    Check,
}

/// Safety levels for commands
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SafetyLevel {
    ReadOnly,
    UserModify,
    SystemModify,
    SystemCritical,
    Destructive,
}

impl SafetyLevel {
    /// Convert to Φ action type for threshold checking
    pub fn to_action_type(&self) -> ActionType {
        match self {
            Self::ReadOnly => ActionType::BasicQuery,
            Self::UserModify => ActionType::StateModifying,
            Self::SystemModify => ActionType::SystemCritical,
            Self::SystemCritical => ActionType::SystemCritical,
            Self::Destructive => ActionType::Irreversible,
        }
    }

    /// Get required Φ threshold
    pub fn required_phi(&self) -> f32 {
        ConsciousnessThresholds::default().threshold_for(self.to_action_type())
    }
}

impl NixOSCommand {
    /// Construct an arbitrary subprocess request.
    ///
    /// String-based command classification is not an authorization boundary.
    /// The legacy safety field is retained in the enum for serialized API
    /// compatibility, but `safety_level()` always treats custom commands as
    /// destructive. Prefer typed `NixOSCommand` variants for supported actions.
    pub fn custom_auto(command: &str, args: Vec<String>) -> Self {
        Self::Custom {
            command: command.to_string(),
            args,
            safety_level: SafetyLevel::Destructive,
        }
    }

    /// Get the safety level of this command
    pub fn safety_level(&self) -> SafetyLevel {
        match self {
            Self::Search { .. } => SafetyLevel::ReadOnly,
            Self::Channel {
                operation: ChannelOperation::List,
            } => SafetyLevel::ReadOnly,
            Self::Flake {
                operation: FlakeOperation::Show,
            } => SafetyLevel::ReadOnly,
            Self::Flake {
                operation: FlakeOperation::Check,
            } => SafetyLevel::ReadOnly,

            Self::EnvInstall { .. } => SafetyLevel::UserModify,
            Self::EnvRemove { .. } => SafetyLevel::UserModify,
            Self::EnvRollback => SafetyLevel::UserModify,
            Self::Channel {
                operation: ChannelOperation::Update { .. },
            } => SafetyLevel::UserModify,
            Self::Channel {
                operation: ChannelOperation::Add { .. },
            } => SafetyLevel::UserModify,
            Self::Channel {
                operation: ChannelOperation::Remove { .. },
            } => SafetyLevel::UserModify,
            Self::Flake {
                operation: FlakeOperation::Update { .. },
            } => SafetyLevel::UserModify,
            Self::Flake {
                operation: FlakeOperation::Lock { .. },
            } => SafetyLevel::UserModify,
            Self::HomeManagerSwitch { .. } => SafetyLevel::UserModify,

            Self::RebuildTest { .. } => SafetyLevel::SystemCritical,
            Self::RebuildBoot { .. } => SafetyLevel::SystemCritical,

            Self::RebuildSwitch { .. } => SafetyLevel::SystemCritical,

            Self::CollectGarbage { .. } => SafetyLevel::Destructive,

            // Never trust caller-controlled metadata to lower the authority
            // required for an arbitrary executable/argument vector.
            Self::Custom { .. } => SafetyLevel::Destructive,
        }
    }

    /// Get the rollback command if available
    pub fn rollback_command(&self) -> Option<NixOSCommand> {
        match self {
            Self::RebuildSwitch { .. } | Self::RebuildTest { .. } | Self::RebuildBoot { .. } => {
                Some(NixOSCommand::Custom {
                    command: "nixos-rebuild".to_string(),
                    args: vec!["switch".to_string(), "--rollback".to_string()],
                    safety_level: SafetyLevel::SystemCritical,
                })
            }
            Self::EnvInstall { .. } | Self::EnvRemove { .. } => {
                Some(NixOSCommand::EnvRollback)
            }
            Self::HomeManagerSwitch { .. } => {
                Some(NixOSCommand::Custom {
                    command: "sh".to_string(),
                    args: vec![
                        "-c".to_string(),
                        "home-manager generations | head -2 | tail -1 | awk '{print $NF}' | xargs -I {} {}/activate".to_string(),
                    ],
                    safety_level: SafetyLevel::UserModify,
                })
            }
            _ => None,
        }
    }

    /// Convert to shell command and arguments
    pub fn to_command(&self) -> (String, Vec<String>) {
        match self {
            Self::RebuildSwitch { flake, extra_args } => {
                let flake_extra = if flake.is_some() { 2 } else { 0 };
                let mut args = Vec::with_capacity(1 + flake_extra + extra_args.len());
                args.push("switch".to_string());
                if let Some(f) = flake {
                    args.push("--flake".to_string());
                    args.push(f.clone());
                }
                args.extend(extra_args.iter().cloned());
                ("nixos-rebuild".to_string(), args)
            }
            Self::RebuildTest { flake, extra_args } => {
                let flake_extra = if flake.is_some() { 2 } else { 0 };
                let mut args = Vec::with_capacity(1 + flake_extra + extra_args.len());
                args.push("test".to_string());
                if let Some(f) = flake {
                    args.push("--flake".to_string());
                    args.push(f.clone());
                }
                args.extend(extra_args.iter().cloned());
                ("nixos-rebuild".to_string(), args)
            }
            Self::RebuildBoot { flake, extra_args } => {
                let flake_extra = if flake.is_some() { 2 } else { 0 };
                let mut args = Vec::with_capacity(1 + flake_extra + extra_args.len());
                args.push("boot".to_string());
                if let Some(f) = flake {
                    args.push("--flake".to_string());
                    args.push(f.clone());
                }
                args.extend(extra_args.iter().cloned());
                ("nixos-rebuild".to_string(), args)
            }
            Self::EnvInstall { packages } => {
                let mut args = Vec::with_capacity(1 + packages.len());
                args.push("-iA".to_string());
                for pkg in packages {
                    args.push(format!("nixpkgs.{pkg}"));
                }
                ("nix-env".to_string(), args)
            }
            Self::EnvRemove { packages } => {
                let mut args = Vec::with_capacity(1 + packages.len());
                args.push("-e".to_string());
                args.extend(packages.iter().cloned());
                ("nix-env".to_string(), args)
            }
            Self::EnvRollback => ("nix-env".to_string(), vec!["--rollback".to_string()]),
            Self::Search { query, json } => {
                let cap = if *json { 4 } else { 3 };
                let mut args = Vec::with_capacity(cap);
                args.push("search".to_string());
                args.push("nixpkgs".to_string());
                args.push(query.clone());
                if *json {
                    args.push("--json".to_string());
                }
                ("nix".to_string(), args)
            }
            Self::Channel { operation } => match operation {
                ChannelOperation::Update { channel } => {
                    let cap = if channel.is_some() { 2 } else { 1 };
                    let mut args = Vec::with_capacity(cap);
                    args.push("--update".to_string());
                    if let Some(ch) = channel {
                        args.push(ch.clone());
                    }
                    ("nix-channel".to_string(), args)
                }
                ChannelOperation::Add { url, name } => (
                    "nix-channel".to_string(),
                    vec!["--add".to_string(), url.clone(), name.clone()],
                ),
                ChannelOperation::Remove { name } => (
                    "nix-channel".to_string(),
                    vec!["--remove".to_string(), name.clone()],
                ),
                ChannelOperation::List => ("nix-channel".to_string(), vec!["--list".to_string()]),
            },
            Self::Flake { operation } => match operation {
                FlakeOperation::Update { inputs } => {
                    let mut args = Vec::with_capacity(2 + inputs.len());
                    args.push("flake".to_string());
                    args.push("update".to_string());
                    args.extend(inputs.iter().cloned());
                    ("nix".to_string(), args)
                }
                FlakeOperation::Lock { inputs } => {
                    let mut args = Vec::with_capacity(2 + 2 * inputs.len());
                    args.push("flake".to_string());
                    args.push("lock".to_string());
                    for input in inputs {
                        args.push("--update-input".to_string());
                        args.push(input.clone());
                    }
                    ("nix".to_string(), args)
                }
                FlakeOperation::Show => (
                    "nix".to_string(),
                    vec!["flake".to_string(), "show".to_string()],
                ),
                FlakeOperation::Check => (
                    "nix".to_string(),
                    vec!["flake".to_string(), "check".to_string()],
                ),
            },
            Self::HomeManagerSwitch { flake } => {
                let cap = if flake.is_some() { 3 } else { 1 };
                let mut args = Vec::with_capacity(cap);
                args.push("switch".to_string());
                if let Some(f) = flake {
                    args.push("--flake".to_string());
                    args.push(f.clone());
                }
                ("home-manager".to_string(), args)
            }
            Self::CollectGarbage {
                older_than_days,
                delete_all,
            } => {
                let cap = 1
                    + if older_than_days.is_some() { 2 } else { 0 }
                    + if *delete_all { 1 } else { 0 };
                let mut args = Vec::with_capacity(cap);
                args.push("-d".to_string());
                if let Some(days) = older_than_days {
                    args.push("--delete-older-than".to_string());
                    args.push(format!("{days}d"));
                }
                if *delete_all {
                    args.push("--delete-old".to_string());
                }
                ("nix-collect-garbage".to_string(), args)
            }
            Self::Custom { command, args, .. } => (command.clone(), args.clone()),
        }
    }
}

/// Result of NixOS command execution
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ExecutionResult {
    /// Command preview only. No process was spawned and no system effect occurred.
    PreviewOnly {
        command: NixOSCommand,
        executable: String,
        args: Vec<String>,
    },
    Success {
        stdout: String,
        stderr: String,
        execution_time_ms: u64,
    },
    /// The direct child exceeded its deadline. System effects are unknown,
    /// even when the child was successfully killed and reaped.
    TimedOut {
        timeout_ms: u64,
        child_reaped: bool,
        stdout: String,
        stderr: String,
        capture_complete: bool,
        kill_error: Option<String>,
    },
    /// Child finality or output-pipe completion could not be established.
    OutcomeUnknown {
        reason: String,
        child_reaped: bool,
        stdout: String,
        stderr: String,
    },
    PendingConfirmation {
        command: NixOSCommand,
        phi: f32,
        required_phi: f32,
        confidence: String,
    },
    RolledBack {
        error: String,
        rollback_output: String,
    },
    FailedNoRollback {
        error: String,
        rollback_error: Option<String>,
    },
    Blocked {
        reason: String,
        safety_level: SafetyLevel,
    },
}

/// NixOS-aware command executor with Φ integration
pub struct NixOSExecutor {
    current_generation: Option<u32>,
    thresholds: ConsciousnessThresholds,
    history: VecDeque<ExecutionRecord>,
    dry_run: bool,
    process_limits: ProcessLimits,
}

/// Record of an execution for learning
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionRecord {
    pub command: NixOSCommand,
    pub phi_at_execution: f32,
    pub result: ExecutionResult,
    pub timestamp_ms: u64,
}

impl Default for NixOSExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl NixOSExecutor {
    pub fn new() -> Self {
        Self {
            current_generation: None,
            thresholds: ConsciousnessThresholds::default(),
            history: VecDeque::with_capacity(1000),
            dry_run: false,
            process_limits: ProcessLimits::default(),
        }
    }

    pub fn with_dry_run(mut self, dry_run: bool) -> Self {
        self.dry_run = dry_run;
        self
    }

    /// Configure bounded child-process runtime and output retention.
    pub fn with_process_limits(mut self, limits: ProcessLimits) -> Self {
        self.process_limits = limits;
        self
    }

    pub fn with_thresholds(mut self, thresholds: ConsciousnessThresholds) -> Self {
        self.thresholds = thresholds;
        self
    }

    /// Capture the current NixOS generation for rollback.
    ///
    /// This read-only probe uses the same time and output bounds as mutations.
    pub async fn capture_generation(&mut self) -> anyhow::Result<u32> {
        let output = match run_command(
            "nixos-rebuild",
            &["list-generations".to_string()],
            self.process_limits,
        )
        .await
        {
            ProcessOutcome::Exited {
                success: true,
                stdout,
                ..
            } => stdout,
            ProcessOutcome::Exited {
                stderr, exit_code, ..
            } => {
                return Err(anyhow::anyhow!(
                    "generation probe exited with {exit_code:?}: {stderr}"
                ));
            }
            ProcessOutcome::SpawnFailed { error } => {
                return Err(anyhow::anyhow!("could not spawn generation probe: {error}"));
            }
            ProcessOutcome::TimedOut {
                child_reaped,
                stderr,
                ..
            } => {
                return Err(anyhow::anyhow!(
                    "generation probe timed out; child_reaped={child_reaped}; stderr={stderr}"
                ));
            }
            ProcessOutcome::OutcomeUnknown { reason, stderr, .. } => {
                return Err(anyhow::anyhow!(
                    "generation probe outcome unknown: {reason}; stderr={stderr}"
                ));
            }
        };

        for line in output.lines() {
            if line.contains("(current)")
                && let Some(gen_str) = line.split_whitespace().next()
                && let Ok(r#gen) = gen_str.trim().parse::<u32>()
            {
                self.current_generation = Some(r#gen);
                info!(generation = r#gen, "Captured current NixOS generation");
                return Ok(r#gen);
            }
        }

        Err(anyhow::anyhow!("Could not determine current generation"))
    }

    /// Execute a NixOS command, gated on `phi` clearing the command's safety
    /// tier threshold (see `SafetyLevel::required_phi`).
    ///
    /// IMPORTANT: `phi` is NOT measured by this function or anywhere else in
    /// this crate — it is whatever the caller passes in. This is a real,
    /// useful tier-based gate (ReadOnly < UserModify < SystemModify <
    /// SystemCritical < Destructive), but it is only as honest as its caller:
    /// a caller that hardcodes a constant here (e.g. `execute(cmd, 0.7)`) has
    /// built a rubber stamp, not a safety check. Callers MUST derive `phi`
    /// from a real confirmation source (an explicit human approval, a
    /// deliberately conservative CLI default, etc.) — never a fixed literal
    /// chosen to clear every tier. If the confirmation already happened
    /// upstream (e.g. a human approved this exact command via a TUI prompt),
    /// call `execute_confirmed` instead, which says so honestly rather than
    /// re-checking a synthetic score. See
    /// SYMTHAEA_NIXOS_MANAGEMENT_IMPROVEMENT_PLAN_2026-07-26.md Phase 1.
    pub async fn execute(&mut self, command: NixOSCommand, phi: f32) -> ExecutionResult {
        let safety = command.safety_level();
        let required_phi = safety.required_phi();

        if phi < required_phi {
            let confidence = PhiAwareScoring::confidence_level(phi);
            return ExecutionResult::PendingConfirmation {
                command,
                phi,
                required_phi,
                confidence: confidence.recommendation().to_string(),
            };
        }

        let (cmd, args) = command.to_command();
        info!(
            command = %cmd,
            args = ?args,
            phi = %phi,
            safety = ?safety,
            "Executing NixOS command"
        );

        if self.dry_run {
            return self.preview(command, phi);
        }

        let start = std::time::Instant::now();
        let result = run_command(&cmd, &args, self.process_limits).await;
        let elapsed = start.elapsed().as_millis() as u64;

        match result {
            ProcessOutcome::Exited {
                success: true,
                stdout,
                stderr,
                ..
            } => {
                let exec_result = ExecutionResult::Success {
                    stdout,
                    stderr,
                    execution_time_ms: elapsed,
                };
                self.record_execution(&command, phi, &exec_result);
                exec_result
            }
            ProcessOutcome::Exited {
                success: false,
                exit_code,
                stdout,
                stderr,
            } => {
                let exec_result = if safety == SafetyLevel::ReadOnly {
                    ExecutionResult::FailedNoRollback {
                        error: format!("read-only command exited with {exit_code:?}: {stderr}"),
                        rollback_error: None,
                    }
                } else {
                    // A non-zero exit proves only that the process ended. It
                    // does not prove that a mutating command had no effects.
                    warn!(
                        command = %cmd,
                        exit_code = ?exit_code,
                        "Mutating command exited unsuccessfully; host state requires reconciliation"
                    );
                    ExecutionResult::OutcomeUnknown {
                        reason: format!(
                            "mutating command exited with {exit_code:?}; partial effects cannot be ruled out"
                        ),
                        child_reaped: true,
                        stdout,
                        stderr,
                    }
                };
                self.record_execution(&command, phi, &exec_result);
                exec_result
            }
            ProcessOutcome::SpawnFailed { error } => {
                let exec_result = ExecutionResult::FailedNoRollback {
                    error: format!("could not spawn command: {error}"),
                    rollback_error: None,
                };
                self.record_execution(&command, phi, &exec_result);
                exec_result
            }
            ProcessOutcome::TimedOut {
                child_reaped,
                stdout,
                stderr,
                capture_complete,
                kill_error,
            } => {
                let exec_result = ExecutionResult::TimedOut {
                    timeout_ms: self.process_limits.timeout.as_millis().min(u64::MAX as u128)
                        as u64,
                    child_reaped,
                    stdout,
                    stderr,
                    capture_complete,
                    kill_error,
                };
                self.record_execution(&command, phi, &exec_result);
                exec_result
            }
            ProcessOutcome::OutcomeUnknown {
                reason,
                child_reaped,
                stdout,
                stderr,
                ..
            } => {
                let exec_result = ExecutionResult::OutcomeUnknown {
                    reason,
                    child_reaped,
                    stdout,
                    stderr,
                };
                self.record_execution(&command, phi, &exec_result);
                exec_result
            }
        }
    }

    /// Execute unconditionally, bypassing the tier-threshold check in
    /// `execute()`. `phi` is recorded for telemetry only (`ExecutionRecord`),
    /// not checked. Only call this when the command was already confirmed by
    /// a real gate elsewhere (e.g. an explicit human approval) — this
    /// function performs no safety check of its own.
    /// Execute an externally authorized command.
    ///
    /// The opaque token must have been returned by ApprovalVerifier and the
    /// binding must be recomputed immediately before this call from the live
    /// target, pre-state and proposed diff. This method also checks that the
    /// token cannot be substituted onto a different command or effect class.
    pub async fn execute_authorized(
        &mut self,
        command: NixOSCommand,
        phi: f32,
        current_binding: &ApprovalBinding,
        approval: VerifiedApproval,
    ) -> ExecutionResult {
        let command_digest = match ApprovalBinding::command_digest(&command) {
            Ok(digest) => digest,
            Err(error) => {
                return ExecutionResult::Blocked {
                    reason: format!("could not digest current command: {error}"),
                    safety_level: SafetyLevel::Destructive,
                };
            }
        };
        let claims = approval.claims();
        let expected_effect = ApprovalEffectClass::from(command.safety_level());

        let binding_matches =
            !current_binding.request_id.is_empty()
                && claims.request_id == current_binding.request_id
                && current_binding.command_digest == command_digest
                && claims.command_digest == command_digest
                && claims.target_identity_digest == current_binding.target_identity_digest
                && claims.pre_state_digest == current_binding.pre_state_digest
                && claims.proposed_diff_digest == current_binding.proposed_diff_digest
                && claims.effect_class == current_binding.effect_class
                && claims.effect_class == expected_effect;

        if !binding_matches {
            return ExecutionResult::Blocked {
                reason: "signed approval no longer matches the current command, target, state, diff or effect class".to_string(),
                safety_level: command.safety_level(),
            };
        }

        // The token is consumed by value and cannot be replayed by the caller.
        self.execute_confirmed(command, phi).await
    }

    /// Execute a command after an authorization decision made by a trusted
    /// external control path (currently the NixWard daemon watchdog).
    ///
    /// # Privileged API
    ///
    /// This method deliberately bypasses the Φ threshold. Callers MUST perform
    /// independent human/policy authorization and bind it to the exact target
    /// and command before calling. It remains public because the daemon is a
    /// separate binary crate; a signed, target-bound approval receipt is a
    /// follow-up requirement. Never expose this method directly to untrusted
    /// model output, plugins or remote clients.
    pub(crate) async fn execute_confirmed(&mut self, command: NixOSCommand, phi: f32) -> ExecutionResult {
        let safety = command.safety_level();
        let (cmd, args) = command.to_command();

        info!(
            command = %cmd,
            args = ?args,
            phi = %phi,
            confirmed = true,
            "Executing confirmed NixOS command"
        );

        if self.dry_run {
            return self.preview(command, phi);
        }

        let start = std::time::Instant::now();
        let result = run_command(&cmd, &args, self.process_limits).await;
        let elapsed = start.elapsed().as_millis() as u64;

        let exec_result = match result {
            ProcessOutcome::Exited {
                success: true,
                stdout,
                stderr,
                ..
            } => ExecutionResult::Success {
                stdout,
                stderr,
                execution_time_ms: elapsed,
            },
            ProcessOutcome::Exited {
                success: false,
                stdout,
                stderr,
                exit_code,
                ..
            } => {
                if safety == SafetyLevel::ReadOnly {
                    ExecutionResult::FailedNoRollback {
                        error: format!("read-only command exited with {exit_code:?}: {stderr}"),
                        rollback_error: None,
                    }
                } else {
                    warn!(
                        command = %cmd,
                        exit_code = ?exit_code,
                        confirmed = true,
                        "Confirmed mutation exited unsuccessfully; host state requires reconciliation"
                    );
                    ExecutionResult::OutcomeUnknown {
                        reason: format!(
                            "confirmed mutating command exited with {exit_code:?}; partial effects cannot be ruled out"
                        ),
                        child_reaped: true,
                        stdout,
                        stderr,
                    }
                }
            }
            ProcessOutcome::SpawnFailed { error } => ExecutionResult::FailedNoRollback {
                error: format!("could not spawn command: {error}"),
                rollback_error: None,
            },
            ProcessOutcome::TimedOut {
                child_reaped,
                stdout,
                stderr,
                capture_complete,
                kill_error,
            } => ExecutionResult::TimedOut {
                timeout_ms: self.process_limits.timeout.as_millis().min(u64::MAX as u128)
                    as u64,
                child_reaped,
                stdout,
                stderr,
                capture_complete,
                kill_error,
            },
            ProcessOutcome::OutcomeUnknown {
                reason,
                child_reaped,
                stdout,
                stderr,
                ..
            } => ExecutionResult::OutcomeUnknown {
                reason,
                child_reaped,
                stdout,
                stderr,
            },
        };

        self.record_execution(&command, phi, &exec_result);
        exec_result
    }

    fn record_execution(&mut self, command: &NixOSCommand, phi: f32, result: &ExecutionResult) {
        let record = ExecutionRecord {
            command: command.clone(),
            phi_at_execution: phi,
            result: result.clone(),
            timestamp_ms: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0),
        };
        self.history.push_back(record);

        if self.history.len() > 1000 {
            self.history.pop_front();
        }
    }

    pub fn history(&self) -> &VecDeque<ExecutionRecord> {
        &self.history
    }

    pub fn success_rate(&self, safety_level: SafetyLevel) -> Option<f32> {
        let matching: Vec<_> = self
            .history
            .iter()
            .filter(|r| r.command.safety_level() == safety_level)
            .collect();

        if matching.is_empty() {
            return None;
        }

        let successes = matching
            .iter()
            .filter(|r| matches!(r.result, ExecutionResult::Success { .. }))
            .count();

        Some(successes as f32 / matching.len() as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;


    #[test]
    fn custom_commands_cannot_downgrade_authority_with_legacy_safety_field() {
        let hostile = NixOSCommand::Custom {
            command: "sh".into(),
            args: vec!["-c".into(), "rm -rf /tmp/nixward-test".into()],
            safety_level: SafetyLevel::ReadOnly,
        };

        assert_eq!(hostile.safety_level(), SafetyLevel::Destructive);
        assert_eq!(
            hostile.safety_level().required_phi(),
            SafetyLevel::Destructive.required_phi()
        );
    }

    #[test]
    fn custom_auto_never_uses_string_heuristics_as_authority() {
        let harmless_looking = NixOSCommand::custom_auto(
            "sh",
            vec!["-c".into(), "echo list; rm -rf /tmp/nixward-test".into()],
        );
        assert_eq!(harmless_looking.safety_level(), SafetyLevel::Destructive);
    }

    #[tokio::test]
    async fn custom_readonly_label_cannot_bypass_phi_gate() {
        let mut executor = NixOSExecutor::new().with_dry_run(true);
        let command = NixOSCommand::Custom {
            command: "sh".into(),
            args: vec!["-c".into(), "echo this-would-mutate".into()],
            safety_level: SafetyLevel::ReadOnly,
        };

        let result = executor.execute(command, 0.2).await;
        assert!(matches!(
            result,
            ExecutionResult::PendingConfirmation {
                required_phi,
                ..
            } if required_phi == SafetyLevel::Destructive.required_phi()
        ));
        assert!(executor.history().is_empty());
    }

    #[test]
    fn test_command_safety_levels() {
        let search = NixOSCommand::Search {
            query: "vim".to_string(),
            json: false,
        };
        assert_eq!(search.safety_level(), SafetyLevel::ReadOnly);

        let install = NixOSCommand::EnvInstall {
            packages: vec!["vim".to_string()],
        };
        assert_eq!(install.safety_level(), SafetyLevel::UserModify);

        let rebuild = NixOSCommand::RebuildSwitch {
            flake: None,
            extra_args: vec![],
        };
        assert_eq!(rebuild.safety_level(), SafetyLevel::SystemCritical);

        let gc = NixOSCommand::CollectGarbage {
            older_than_days: Some(7),
            delete_all: false,
        };
        assert_eq!(gc.safety_level(), SafetyLevel::Destructive);
    }

    #[test]
    fn test_command_to_shell() {
        let install = NixOSCommand::EnvInstall {
            packages: vec!["vim".to_string(), "git".to_string()],
        };
        let (cmd, args) = install.to_command();
        assert_eq!(cmd, "nix-env");
        assert_eq!(args, vec!["-iA", "nixpkgs.vim", "nixpkgs.git"]);

        let search = NixOSCommand::Search {
            query: "editor".to_string(),
            json: true,
        };
        let (cmd, args) = search.to_command();
        assert_eq!(cmd, "nix");
        assert_eq!(args, vec!["search", "nixpkgs", "editor", "--json"]);
    }

    #[test]
    fn test_rollback_commands() {
        let rebuild = NixOSCommand::RebuildSwitch {
            flake: None,
            extra_args: vec![],
        };
        assert!(rebuild.rollback_command().is_some());

        let install = NixOSCommand::EnvInstall {
            packages: vec!["vim".to_string()],
        };
        assert!(install.rollback_command().is_some());

        let search = NixOSCommand::Search {
            query: "vim".to_string(),
            json: false,
        };
        assert!(search.rollback_command().is_none());
    }

    #[test]
    fn test_safety_to_phi() {
        assert_eq!(SafetyLevel::ReadOnly.required_phi(), 0.2);
        assert_eq!(SafetyLevel::UserModify.required_phi(), 0.3);
        assert_eq!(SafetyLevel::SystemCritical.required_phi(), 0.4);
        assert_eq!(SafetyLevel::Destructive.required_phi(), 0.6);
    }

    #[tokio::test]
    async fn test_dry_run_execution() {
        let mut executor = NixOSExecutor::new().with_dry_run(true);

        let search = NixOSCommand::Search {
            query: "vim".to_string(),
            json: false,
        };
        let result = executor.execute(search, 0.5).await;

        match result {
            ExecutionResult::PreviewOnly {
                executable,
                args,
                ..
            } => {
                assert_eq!(executable, "nix");
                assert!(args.iter().any(|arg| arg == "search"));
            }
            other => panic!("Expected PreviewOnly, got {other:?}"),
        }
        assert_eq!(executor.history().len(), 1);
        assert_eq!(
            executor.success_rate(SafetyLevel::ReadOnly),
            Some(0.0),
            "a preview is recorded but never counted as an execution success"
        );
    }

    #[tokio::test]
    async fn test_phi_gating() {
        let mut executor = NixOSExecutor::new().with_dry_run(true);

        let rebuild = NixOSCommand::RebuildSwitch {
            flake: None,
            extra_args: vec![],
        };
        let result = executor.execute(rebuild, 0.2).await;

        match result {
            ExecutionResult::PendingConfirmation {
                phi, required_phi, ..
            } => {
                assert_eq!(phi, 0.2);
                assert!(required_phi > phi);
            }
            _ => panic!("Expected pending confirmation"),
        }
    }

    #[tokio::test]
    async fn test_execute_confirmed_bypasses_phi_check() {
        // execute_confirmed must run a command that execute() would gate,
        // documenting that this path is reserved for already-approved
        // actions rather than performing its own safety check.
        let mut executor = NixOSExecutor::new().with_dry_run(true);

        let rebuild = NixOSCommand::RebuildSwitch {
            flake: None,
            extra_args: vec![],
        };
        // phi=0.0 is below every tier's threshold, including Destructive's
        // 0.6 — execute() would refuse this; execute_confirmed must not.
        let result = executor.execute_confirmed(rebuild, 0.0).await;

        match result {
            ExecutionResult::PreviewOnly { command, .. } => {
                assert!(matches!(command, NixOSCommand::RebuildSwitch { .. }));
            }
            other => panic!("Expected PreviewOnly, got {:?}", other),
        }
    }

    #[test]
    fn test_rebuild_with_flake_to_command() {
        let cmd = NixOSCommand::RebuildSwitch {
            flake: Some(".#myhost".to_string()),
            extra_args: vec!["--show-trace".to_string()],
        };
        let (bin, args) = cmd.to_command();
        assert_eq!(bin, "nixos-rebuild");
        assert!(args.contains(&"switch".to_string()));
        assert!(args.contains(&"--flake".to_string()));
        assert!(args.contains(&".#myhost".to_string()));
        assert!(args.contains(&"--show-trace".to_string()));
    }

    #[test]
    fn test_rebuild_test_and_boot_to_command() {
        let test_cmd = NixOSCommand::RebuildTest {
            flake: None,
            extra_args: vec![],
        };
        let (bin, args) = test_cmd.to_command();
        assert_eq!(bin, "nixos-rebuild");
        assert_eq!(args[0], "test");

        let boot_cmd = NixOSCommand::RebuildBoot {
            flake: None,
            extra_args: vec![],
        };
        let (bin, args) = boot_cmd.to_command();
        assert_eq!(bin, "nixos-rebuild");
        assert_eq!(args[0], "boot");
    }

    #[test]
    fn test_channel_operations_to_command() {
        let list = NixOSCommand::Channel {
            operation: ChannelOperation::List,
        };
        let (bin, args) = list.to_command();
        assert_eq!(bin, "nix-channel");
        assert!(args.contains(&"--list".to_string()));

        let update = NixOSCommand::Channel {
            operation: ChannelOperation::Update {
                channel: Some("nixos".into()),
            },
        };
        let (bin, args) = update.to_command();
        assert_eq!(bin, "nix-channel");
        assert!(args.contains(&"--update".to_string()));
        assert!(args.contains(&"nixos".to_string()));

        let add = NixOSCommand::Channel {
            operation: ChannelOperation::Add {
                url: "https://nixos.org/channels/nixpkgs-unstable".into(),
                name: "nixpkgs".into(),
            },
        };
        let (bin, args) = add.to_command();
        assert_eq!(bin, "nix-channel");
        assert!(args.contains(&"--add".to_string()));

        let remove = NixOSCommand::Channel {
            operation: ChannelOperation::Remove {
                name: "nixpkgs".into(),
            },
        };
        let (bin, args) = remove.to_command();
        assert_eq!(bin, "nix-channel");
        assert!(args.contains(&"--remove".to_string()));
    }

    #[test]
    fn test_flake_operations_to_command() {
        let update = NixOSCommand::Flake {
            operation: FlakeOperation::Update {
                inputs: vec!["nixpkgs".into()],
            },
        };
        let (bin, args) = update.to_command();
        assert_eq!(bin, "nix");
        assert!(args.contains(&"flake".to_string()));
        assert!(args.contains(&"update".to_string()));
        assert!(args.contains(&"nixpkgs".to_string()));

        let lock = NixOSCommand::Flake {
            operation: FlakeOperation::Lock {
                inputs: vec!["nixpkgs".into()],
            },
        };
        let (bin, args) = lock.to_command();
        assert_eq!(bin, "nix");
        assert!(args.contains(&"lock".to_string()));
        assert!(args.contains(&"--update-input".to_string()));
    }

    #[test]
    fn test_home_manager_to_command() {
        let hm = NixOSCommand::HomeManagerSwitch {
            flake: Some(".".into()),
        };
        let (bin, args) = hm.to_command();
        assert_eq!(bin, "home-manager");
        assert!(args.contains(&"switch".to_string()));
        assert!(args.contains(&"--flake".to_string()));
    }

    #[test]
    fn test_gc_to_command() {
        let gc = NixOSCommand::CollectGarbage {
            older_than_days: Some(30),
            delete_all: false,
        };
        let (bin, args) = gc.to_command();
        assert_eq!(bin, "nix-collect-garbage");
        assert!(args.contains(&"--delete-older-than".to_string()));
        assert!(args.contains(&"30d".to_string()));

        let gc_all = NixOSCommand::CollectGarbage {
            older_than_days: None,
            delete_all: true,
        };
        let (_, args) = gc_all.to_command();
        assert!(args.contains(&"--delete-old".to_string()));
    }

    #[test]
    fn test_custom_auto_classify_search() {
        let cmd =
            NixOSCommand::custom_auto("nix", vec!["search".into(), "nixpkgs".into(), "vim".into()]);
        assert_eq!(cmd.safety_level(), SafetyLevel::ReadOnly);
    }

    #[test]
    fn test_custom_auto_classify_rebuild() {
        let cmd = NixOSCommand::custom_auto("nixos-rebuild", vec!["switch".into()]);
        assert_eq!(cmd.safety_level(), SafetyLevel::SystemCritical);
    }

    #[test]
    fn test_custom_auto_classify_gc() {
        let cmd = NixOSCommand::custom_auto("nix-collect-garbage", vec!["-d".into()]);
        assert_eq!(cmd.safety_level(), SafetyLevel::Destructive);
    }

    #[test]
    fn test_custom_auto_classify_unknown() {
        // Unknown commands default to SystemCritical (conservative)
        let cmd = NixOSCommand::custom_auto("some-unknown-tool", vec![]);
        assert_eq!(cmd.safety_level(), SafetyLevel::SystemCritical);
    }

    #[test]
    fn test_custom_command_safety() {
        let custom = NixOSCommand::Custom {
            command: "echo".to_string(),
            args: vec!["hello".to_string()],
            safety_level: SafetyLevel::ReadOnly,
        };
        assert_eq!(custom.safety_level(), SafetyLevel::ReadOnly);
        let (bin, args) = custom.to_command();
        assert_eq!(bin, "echo");
        assert_eq!(args, vec!["hello"]);
    }

    #[test]
    fn test_all_safety_levels_complete() {
        // Verify every safety level maps to a valid action type
        for level in [
            SafetyLevel::ReadOnly,
            SafetyLevel::UserModify,
            SafetyLevel::SystemCritical,
            SafetyLevel::SystemCritical,
            SafetyLevel::Destructive,
        ] {
            let phi = level.required_phi();
            assert!(
                (0.0..=1.0).contains(&phi),
                "Phi for {:?} out of range: {}",
                level,
                phi
            );
        }
    }

    #[test]
    fn test_rollback_all_rebuild_variants() {
        let switch = NixOSCommand::RebuildSwitch {
            flake: None,
            extra_args: vec![],
        };
        let test = NixOSCommand::RebuildTest {
            flake: None,
            extra_args: vec![],
        };
        let boot = NixOSCommand::RebuildBoot {
            flake: None,
            extra_args: vec![],
        };
        let hm = NixOSCommand::HomeManagerSwitch { flake: None };
        let gc = NixOSCommand::CollectGarbage {
            older_than_days: None,
            delete_all: false,
        };

        assert!(switch.rollback_command().is_some());
        assert!(test.rollback_command().is_some());
        assert!(boot.rollback_command().is_some());
        assert!(hm.rollback_command().is_some());
        assert!(
            gc.rollback_command().is_none(),
            "GC should not have rollback"
        );
    }

    #[tokio::test]
    async fn test_dry_run_skips_history() {
        // Dry-run returns before recording to history (by design)
        let mut executor = NixOSExecutor::new().with_dry_run(true);
        assert!(executor.history().is_empty());

        let cmd = NixOSCommand::Search {
            query: "test".into(),
            json: false,
        };
        executor.execute(cmd, 0.5).await;
        assert!(
            executor.history().is_empty(),
            "Dry-run should not record to history"
        );
    }

    #[tokio::test]
    async fn test_phi_gated_skips_history() {
        // Phi-gated PendingConfirmation also doesn't record
        let mut executor = NixOSExecutor::new().with_dry_run(true);
        let cmd = NixOSCommand::RebuildSwitch {
            flake: None,
            extra_args: vec![],
        };
        executor.execute(cmd, 0.1).await; // phi=0.1 < 0.4 required
        assert!(
            executor.history().is_empty(),
            "Phi-gated should not record to history"
        );
    }

    #[test]
    fn test_success_rate_no_history() {
        let executor = NixOSExecutor::new();
        assert!(executor.success_rate(SafetyLevel::ReadOnly).is_none());
        assert!(executor.success_rate(SafetyLevel::UserModify).is_none());
    }

    #[test]
    fn test_history_ring_buffer_eviction() {
        let mut executor = NixOSExecutor::new();
        // Fill beyond 1000 entries
        for i in 0..1005 {
            let record = ExecutionRecord {
                command: NixOSCommand::Search {
                    query: format!("pkg{i}"),
                    json: false,
                },
                phi_at_execution: 0.5,
                result: ExecutionResult::Success {
                    stdout: String::new(),
                    stderr: String::new(),
                    execution_time_ms: 0,
                },
                timestamp_ms: i as u64,
            };
            executor.history.push_back(record);
            if executor.history.len() > 1000 {
                executor.history.pop_front();
            }
        }
        assert_eq!(executor.history.len(), 1000);
        // Oldest entry should be pkg5 (0..4 evicted)
        if let NixOSCommand::Search { query, .. } = &executor.history[0].command {
            assert_eq!(query, "pkg5");
        } else {
            panic!("Expected Search command");
        }
    }

    #[test]
    fn test_to_command_capacity_hints() {
        // Ensure pre-allocated capacity is sufficient (no reallocation panics)
        let cmd = NixOSCommand::RebuildSwitch {
            flake: Some(".#host".into()),
            extra_args: vec!["--show-trace".into(), "--verbose".into()],
        };
        let (_, args) = cmd.to_command();
        assert_eq!(args.len(), 5); // switch, --flake, .#host, --show-trace, --verbose

        let cmd = NixOSCommand::CollectGarbage {
            older_than_days: Some(30),
            delete_all: true,
        };
        let (_, args) = cmd.to_command();
        assert_eq!(args.len(), 4); // -d, --delete-older-than, 30d, --delete-old
    }

    #[test]
    fn test_command_serde_roundtrip() {
        let cmd = NixOSCommand::RebuildSwitch {
            flake: Some(".#host".into()),
            extra_args: vec!["--show-trace".into()],
        };
        let json = serde_json::to_string(&cmd).unwrap();
        let restored: NixOSCommand = serde_json::from_str(&json).unwrap();
        let (bin, args) = restored.to_command();
        assert_eq!(bin, "nixos-rebuild");
        assert!(args.contains(&".#host".to_string()));
    }


    #[cfg(unix)]
    #[tokio::test]
    async fn authorized_execution_rejects_command_drift_before_spawn() {
        use crate::approval::{ApprovalBinding, ApprovalEffectClass, ApprovalSigner, ApprovalVerifier};

        let approved_command = NixOSCommand::Custom {
            command: "systemctl".into(),
            args: vec!["restart".into(), "sshd.service".into()],
            safety_level: SafetyLevel::SystemCritical,
        };
        let changed_command = NixOSCommand::Custom {
            command: "systemctl".into(),
            args: vec!["restart".into(), "nginx.service".into()],
            safety_level: SafetyLevel::SystemCritical,
        };
        let binding = ApprovalBinding {
            request_id: "request-drift".into(),
            command_digest: ApprovalBinding::command_digest(&approved_command).unwrap(),
            target_identity_digest: blake3::hash(b"target").to_hex().to_string(),
            pre_state_digest: blake3::hash(b"pre-state").to_hex().to_string(),
            proposed_diff_digest: blake3::hash(b"diff").to_hex().to_string(),
            effect_class: ApprovalEffectClass::SystemCritical,
        };
        let signer = ApprovalSigner::from_bytes([11_u8; 32]);
        let dir = tempfile::tempdir().unwrap();
        let verifier = ApprovalVerifier::new(
            signer.verifying_key_bytes(),
            dir.path().join("nonces"),
            300,
        )
        .unwrap();
        let receipt = signer.issue(&binding, 1_000, 60).unwrap();
        let verified = verifier.verify_and_consume(&receipt, &binding, 1_001).unwrap();

        let mut executor = NixOSExecutor::new().with_dry_run(true);
        let result = executor
            .execute_authorized(changed_command, 1.0, &binding, verified)
            .await;

        assert!(matches!(result, ExecutionResult::Blocked { .. }));
        assert!(executor.history().is_empty());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn authorized_execution_accepts_exact_command_and_binding() {
        use crate::approval::{ApprovalBinding, ApprovalEffectClass, ApprovalSigner, ApprovalVerifier};

        let command = NixOSCommand::Custom {
            command: "systemctl".into(),
            args: vec!["is-active".into(), "sshd.service".into()],
            safety_level: SafetyLevel::ReadOnly,
        };
        let binding = ApprovalBinding {
            request_id: "request-exact".into(),
            command_digest: ApprovalBinding::command_digest(&command).unwrap(),
            target_identity_digest: blake3::hash(b"target").to_hex().to_string(),
            pre_state_digest: blake3::hash(b"pre-state").to_hex().to_string(),
            proposed_diff_digest: blake3::hash(b"diff").to_hex().to_string(),
            effect_class: ApprovalEffectClass::ReadOnly,
        };
        let signer = ApprovalSigner::from_bytes([12_u8; 32]);
        let dir = tempfile::tempdir().unwrap();
        let verifier = ApprovalVerifier::new(
            signer.verifying_key_bytes(),
            dir.path().join("nonces"),
            300,
        )
        .unwrap();
        let receipt = signer.issue(&binding, 1_000, 60).unwrap();
        let verified = verifier.verify_and_consume(&receipt, &binding, 1_001).unwrap();

        let mut executor = NixOSExecutor::new().with_dry_run(true);
        let result = executor
            .execute_authorized(command, 0.0, &binding, verified)
            .await;
        assert!(matches!(result, ExecutionResult::PreviewOnly { .. }));
        assert_eq!(executor.history().len(), 1);
        assert_eq!(executor.success_rate(SafetyLevel::ReadOnly), Some(0.0));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn confirmed_timeout_is_unknown_and_recorded() {
        let limits = ProcessLimits {
            timeout: std::time::Duration::from_millis(100),
            kill_grace: std::time::Duration::from_secs(2),
            output_limit_bytes: 4096,
        };
        let mut executor = NixOSExecutor::new().with_process_limits(limits);
        let command = NixOSCommand::Custom {
            command: "sh".into(),
            args: vec!["-c".into(), "sleep 5".into()],
            safety_level: SafetyLevel::ReadOnly,
        };

        let result = executor.execute_confirmed(command, 0.2).await;
        assert!(matches!(result, ExecutionResult::TimedOut { .. }));
        assert_eq!(executor.history().len(), 1);
        assert_eq!(executor.success_rate(SafetyLevel::ReadOnly), Some(0.0));
    }


    #[cfg(unix)]
    #[tokio::test]
    async fn nonzero_mutating_exit_requires_reconciliation() {
        let limits = ProcessLimits {
            timeout: std::time::Duration::from_secs(3),
            kill_grace: std::time::Duration::from_secs(1),
            output_limit_bytes: 4096,
        };
        let mut executor = NixOSExecutor::new().with_process_limits(limits);
        let marker = std::env::temp_dir().join(format!(
            "nixward-partial-mutation-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or_default()
        ));
        let command = NixOSCommand::Custom {
            command: "sh".into(),
            args: vec![
                "-c".into(),
                "printf partial > \"$1\"; exit 7".into(),
                "nixward-partial-mutation-test".into(),
                marker.to_string_lossy().into_owned(),
            ],
            safety_level: SafetyLevel::UserModify,
        };

        let result = executor.execute_confirmed(command, 0.3).await;
        assert!(matches!(
            result,
            ExecutionResult::OutcomeUnknown {
                child_reaped: true,
                ..
            }
        ));
        assert_eq!(
            std::fs::read_to_string(&marker).expect("partial mutation marker"),
            "partial",
            "the command changed state before returning non-zero"
        );
        std::fs::remove_file(marker).expect("remove partial mutation marker");
        assert_eq!(executor.success_rate(SafetyLevel::UserModify), Some(0.0));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn nonzero_read_only_exit_remains_a_known_failure() {
        let limits = ProcessLimits {
            timeout: std::time::Duration::from_secs(3),
            kill_grace: std::time::Duration::from_secs(1),
            output_limit_bytes: 4096,
        };
        let mut executor = NixOSExecutor::new().with_process_limits(limits);
        let command = NixOSCommand::Custom {
            command: "sh".into(),
            args: vec!["-c".into(), "exit 7".into()],
            safety_level: SafetyLevel::ReadOnly,
        };

        let result = executor.execute_confirmed(command, 0.2).await;
        assert!(matches!(result, ExecutionResult::FailedNoRollback { .. }));
        assert_eq!(executor.history().len(), 1);
    }


    #[cfg(unix)]
    #[tokio::test]
    async fn execute_nonzero_mutating_exit_requires_reconciliation() {
        let limits = ProcessLimits {
            timeout: std::time::Duration::from_secs(3),
            kill_grace: std::time::Duration::from_secs(1),
            output_limit_bytes: 4096,
        };
        let mut executor = NixOSExecutor::new().with_process_limits(limits);
        let command = NixOSCommand::Custom {
            command: "sh".into(),
            args: vec!["-c".into(), "echo partial; exit 8".into()],
            safety_level: SafetyLevel::SystemCritical,
        };

        let result = executor.execute(command, 0.4).await;
        assert!(matches!(
            result,
            ExecutionResult::OutcomeUnknown {
                child_reaped: true,
                ..
            }
        ));
        assert_eq!(executor.history().len(), 1);
        assert_eq!(executor.success_rate(SafetyLevel::SystemCritical), Some(0.0));
    }

}
