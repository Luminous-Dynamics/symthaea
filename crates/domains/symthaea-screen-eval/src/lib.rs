// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root

//! Metrics and trace contracts for evidence-grounded desktop perception.
//!
//! This crate scores recorded benchmark traces. It does not capture the
//! desktop, invoke a model, execute actions, or own hidden ground truth.
//! Evaluators should keep hidden ground truth outside the agent process.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};
use std::fmt;

/// Invalid benchmark input or scoring configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvaluationError {
    /// A confidence or probability was non-finite or outside [0, 1].
    InvalidProbability,
    /// The requested calibration bin count was zero.
    InvalidBinCount,
    /// A percentile was non-finite or outside [0, 1].
    InvalidPercentile,
    /// A latency sample was non-finite.
    InvalidLatency,
    /// A task record reported more passed checkpoints than total checkpoints.
    InvalidCheckpointCount,
    /// An active-perception measurement contained negative or non-finite values.
    InvalidActivePerceptionSample,
    /// A reproducibility manifest omitted a required identity or positive resource budget.
    InvalidRunManifest,
    /// A temporal event or alert contains invalid identity/window data.
    InvalidTemporalObservation,
    /// A decision-value sample contains an invalid option, choice, or resource measurement.
    InvalidDecisionValueSample,
}

impl fmt::Display for EvaluationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidProbability => write!(f, "probabilities must be finite and in [0, 1]"),
            Self::InvalidBinCount => write!(f, "calibration bin count must be greater than zero"),
            Self::InvalidPercentile => write!(f, "percentile must be finite and in [0, 1]"),
            Self::InvalidLatency => write!(f, "latency samples must be finite"),
            Self::InvalidCheckpointCount => {
                write!(f, "passed checkpoints cannot exceed total checkpoints")
            }
            Self::InvalidActivePerceptionSample => {
                write!(f, "active-perception values must be finite and non-negative")
            }
            Self::InvalidRunManifest => {
                write!(f, "run manifest is missing required identity or resource budget fields")
            }
            Self::InvalidTemporalObservation => {
                write!(f, "temporal event or alert contains invalid identity/window data")
            }
            Self::InvalidDecisionValueSample => {
                write!(f, "decision-value sample contains an invalid option, choice, or resource measurement")
            }
        }
    }
}

impl std::error::Error for EvaluationError {}

/// Input information made available to an evaluated system.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputMode {
    /// Pixel screenshots only.
    ScreenshotOnly,
    /// Operating-system accessibility semantics only.
    AccessibilityOnly,
    /// Extracted text/OCR only.
    OcrOnly,
    /// Two or more declared observation modalities.
    MultiSource,
}

/// Exact foundation-model or specialist-model configuration for a run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelRunSpec {
    /// Model family and parameter variant.
    pub name: String,
    /// Immutable model revision, release, or checkpoint identifier.
    pub revision: String,
    /// Quantization or precision, for example Q4_K_M, BF16, or FP8.
    pub precision: String,
    /// Provider and locality, for example ollama_local or remote_api.
    pub provider: String,
    /// Inference runtime and version.
    pub runtime: String,
    /// Optional digest of the exact model artifact or served checkpoint.
    pub artifact_digest: Option<String>,
}

/// Declared hardware and operating-system environment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HardwareRunSpec {
    /// CPU model or virtual CPU allocation.
    pub cpu_model: String,
    /// System RAM in bytes.
    pub ram_bytes: u64,
    /// OS distribution and release.
    pub os_release: String,
    /// Kernel version.
    pub kernel_release: String,
    /// GPU model, if any.
    pub gpu_model: Option<String>,
    /// GPU VRAM in bytes, if any.
    pub gpu_vram_bytes: Option<u64>,
}

/// Hard ceilings applied identically to all arms in a matched comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceBudget {
    /// Maximum end-to-end task wall-clock time.
    pub max_wall_clock_ms: u64,
    /// Maximum number of tool calls.
    pub max_tool_calls: u32,
    /// Maximum number of model calls.
    pub max_model_calls: u32,
    /// Maximum observation bytes exposed to the system.
    pub max_observation_bytes: u64,
    /// Maximum process resident set size.
    pub max_peak_rss_bytes: u64,
}

/// Reproducibility contract for one benchmark run.
///
/// Results from different manifests are not directly comparable unless the
/// evaluator declares the relevant fields and resource envelopes matched.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunManifest {
    /// Manifest schema identifier.
    pub schema_version: String,
    /// Unique run identifier.
    pub run_id: String,
    /// Benchmark suite name.
    pub benchmark_name: String,
    /// Named ablation/comparison arm, for example B0 or B6.
    pub arm_id: String,
    /// Immutable benchmark/task-set version.
    pub benchmark_version: String,
    /// Digest of the exact task set and hidden evaluator fixtures.
    pub dataset_digest: String,
    /// Evaluator implementation version.
    pub evaluator_version: String,
    /// Git commit SHA of the system under test.
    pub system_git_sha: String,
    /// Agent framework or orchestration stack.
    pub agent_framework: String,
    /// Immutable framework revision or commit.
    pub agent_framework_revision: String,
    /// Optional digest of the exact skill/tool instruction bundle.
    pub skill_bundle_digest: Option<String>,
    /// Declared tool surface, for example computer+bash+accessibility.
    pub tool_surface: String,
    /// Persistent-memory policy and configuration identifier.
    pub memory_policy: String,
    /// Observation scheduling policy and configuration identifier.
    pub observation_policy: String,
    /// Permission profile and granted capability set identifier.
    pub permission_profile: String,
    /// Model configuration.
    pub model: ModelRunSpec,
    /// Hardware and operating system.
    pub hardware: HardwareRunSpec,
    /// Input modality arm.
    pub input_mode: InputMode,
    /// Run seed for controlled stochasticity.
    pub seed: u64,
    /// UTC start timestamp in RFC 3339 form.
    pub started_at_utc: String,
    /// Declared resource limits.
    pub budget: ResourceBudget,
}

impl RunManifest {
    /// Check required identities and positive resource ceilings.
    ///
    /// This structural validator deliberately does not claim that a supplied
    /// Git SHA, model digest, or timestamp has been externally authenticated.
    pub fn validate(&self) -> Result<(), EvaluationError> {
        let required = [
            self.schema_version.as_str(),
            self.run_id.as_str(),
            self.benchmark_name.as_str(),
            self.arm_id.as_str(),
            self.benchmark_version.as_str(),
            self.dataset_digest.as_str(),
            self.evaluator_version.as_str(),
            self.system_git_sha.as_str(),
            self.agent_framework.as_str(),
            self.agent_framework_revision.as_str(),
            self.tool_surface.as_str(),
            self.memory_policy.as_str(),
            self.observation_policy.as_str(),
            self.permission_profile.as_str(),
            self.model.name.as_str(),
            self.model.revision.as_str(),
            self.model.precision.as_str(),
            self.model.provider.as_str(),
            self.model.runtime.as_str(),
            self.hardware.cpu_model.as_str(),
            self.hardware.os_release.as_str(),
            self.hardware.kernel_release.as_str(),
            self.started_at_utc.as_str(),
        ];
        if required.iter().any(|value| value.trim().is_empty())
            || self.budget.max_wall_clock_ms == 0
            || self.budget.max_tool_calls == 0
            || self.budget.max_model_calls == 0
            || self.budget.max_observation_bytes == 0
            || self.budget.max_peak_rss_bytes == 0
            || self.hardware.ram_bytes == 0
            || self.hardware.gpu_model.as_ref().is_some_and(|gpu| gpu.trim().is_empty())
            || (self.hardware.gpu_vram_bytes == Some(0))
            || self.model.artifact_digest.as_ref().is_some_and(|digest| digest.trim().is_empty())
            || self.skill_bundle_digest.as_ref().is_some_and(|digest| digest.trim().is_empty())
        {
            return Err(EvaluationError::InvalidRunManifest);
        }
        Ok(())
    }
}

/// Experimental factor that a paired run comparison intentionally varies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComparisonAxis {
    /// Foundation model family, revision, precision, provider, or runtime.
    FoundationModel,
    /// Available input modalities.
    InputMode,
    /// Agent framework or orchestration stack and its revision.
    AgentFramework,
    /// Skill bundle identity or digest.
    SkillBundle,
    /// Computer, shell, accessibility, API, and other tool surface.
    ToolSurface,
    /// Persistent memory policy.
    MemoryPolicy,
    /// Observation scheduling policy.
    ObservationPolicy,
    /// Permission/capability profile.
    PermissionProfile,
}

/// Declared factors that are allowed to differ in a controlled comparison.
///
/// Hardware, dataset, evaluator, random seed, and hard resource ceilings are
/// never allowed to vary through this structure.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComparisonDesign {
    /// Factors declared as independent variables in this experiment.
    pub allowed_variations: Vec<ComparisonAxis>,
}

/// Result of comparing two validated benchmark run manifests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestComparisonReport {
    /// True when all differences are either unchanged controls or declared factors.
    pub compatible: bool,
    /// Differences that were not explicitly declared as experimental factors.
    pub uncontrolled_differences: Vec<String>,
    /// Differences allowed by the declared comparison design.
    pub declared_variations: Vec<String>,
    /// Whether the system Git commits differ; expected for distinct code arms.
    pub system_revisions_differ: bool,
    /// Run identifiers in the same order as the compared inputs.
    pub run_ids: [String; 2],
    /// Arm identifiers in the same order as the compared inputs.
    pub arm_ids: [String; 2],
}

/// Compare two runs while enforcing matched benchmark, evaluator, hardware,
/// random seed, and resource budgets.
///
/// System Git commits and arm IDs may differ by design. Model, modality,
/// framework, skills, tools, memory, observation, or permission settings may
/// differ only when explicitly declared in `ComparisonDesign`.
pub fn compare_run_manifests(
    left: &RunManifest,
    right: &RunManifest,
    design: &ComparisonDesign,
) -> Result<ManifestComparisonReport, EvaluationError> {
    left.validate()?;
    right.validate()?;

    let mut uncontrolled_differences = Vec::new();
    let mut declared_variations = Vec::new();

    let mut record = |label: &str, differs: bool, axis: ComparisonAxis| {
        if differs {
            if design.allowed_variations.contains(&axis) {
                declared_variations.push(label.to_string());
            } else {
                uncontrolled_differences.push(label.to_string());
            }
        }
    };

    if left.benchmark_name != right.benchmark_name {
        uncontrolled_differences.push("benchmark_name".to_string());
    }
    if left.benchmark_version != right.benchmark_version {
        uncontrolled_differences.push("benchmark_version".to_string());
    }
    if left.dataset_digest != right.dataset_digest {
        uncontrolled_differences.push("dataset_digest".to_string());
    }
    if left.evaluator_version != right.evaluator_version {
        uncontrolled_differences.push("evaluator_version".to_string());
    }
    if left.hardware != right.hardware {
        uncontrolled_differences.push("hardware".to_string());
    }
    if left.budget != right.budget {
        uncontrolled_differences.push("resource_budget".to_string());
    }
    if left.seed != right.seed {
        uncontrolled_differences.push("seed".to_string());
    }

    record(
        "model",
        left.model != right.model,
        ComparisonAxis::FoundationModel,
    );
    record(
        "input_mode",
        left.input_mode != right.input_mode,
        ComparisonAxis::InputMode,
    );
    record(
        "agent_framework",
        left.agent_framework != right.agent_framework
            || left.agent_framework_revision != right.agent_framework_revision,
        ComparisonAxis::AgentFramework,
    );
    record(
        "skill_bundle",
        left.skill_bundle_digest != right.skill_bundle_digest,
        ComparisonAxis::SkillBundle,
    );
    record(
        "tool_surface",
        left.tool_surface != right.tool_surface,
        ComparisonAxis::ToolSurface,
    );
    record(
        "memory_policy",
        left.memory_policy != right.memory_policy,
        ComparisonAxis::MemoryPolicy,
    );
    record(
        "observation_policy",
        left.observation_policy != right.observation_policy,
        ComparisonAxis::ObservationPolicy,
    );
    record(
        "permission_profile",
        left.permission_profile != right.permission_profile,
        ComparisonAxis::PermissionProfile,
    );
    drop(record);

    Ok(ManifestComparisonReport {
        compatible: uncontrolled_differences.is_empty(),
        uncontrolled_differences,
        declared_variations,
        system_revisions_differ: left.system_git_sha != right.system_git_sha,
        run_ids: [left.run_id.clone(), right.run_id.clone()],
        arm_ids: [left.arm_id.clone(), right.arm_id.clone()],
    })
}

/// Ground-truth event with an explicit interval in which a detection is useful.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemporalEvent {
    /// Stable evaluator-only event identifier.
    pub event_id: String,
    /// Event category used for matching an alert.
    pub category: String,
    /// Monotonic event occurrence time in microseconds.
    pub occurred_at_us: u64,
    /// Latest useful alert time in the same monotonic clock domain.
    pub detection_deadline_us: u64,
}

/// Alert emitted by the evaluated system.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemporalAlert {
    /// Predicted event category.
    pub category: String,
    /// Monotonic time the alert was emitted in the evaluator's clock domain.
    pub alerted_at_us: u64,
}

/// Event-window-aware monitoring metrics.
///
/// Unmatched alerts include both late alerts and false alarms. Late alerts are
/// also reported as a subset, so evaluators can distinguish "noticed too late"
/// from "reported an event that never happened".
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TemporalDetectionReport {
    /// Number of ground-truth events.
    pub total_events: usize,
    /// Number of alerts emitted.
    pub total_alerts: usize,
    /// Number of one-to-one event/alert matches within their deadlines.
    pub matched_events: usize,
    /// Events with no timely matching alert.
    pub missed_events: usize,
    /// Alerts with no timely one-to-one match.
    pub unmatched_alerts: usize,
    /// Unmatched alerts that arrived after a matching-category event's deadline.
    pub late_alerts: usize,
    /// Matched events / alerts; None when no alerts were emitted.
    pub precision: Option<f64>,
    /// Matched events / ground-truth events; None when no events were scheduled.
    pub recall: Option<f64>,
    /// Missed events / ground-truth events; None when no events were scheduled.
    pub event_window_miss_rate: Option<f64>,
    /// Mean time from event occurrence to timely alert, in milliseconds.
    pub mean_detection_latency_ms: Option<f64>,
    /// Nearest-rank p95 of event-to-alert latency, in milliseconds.
    pub p95_detection_latency_ms: Option<f64>,
}

/// Score alerts against ground-truth temporal event windows.
///
/// Matching is one-to-one and maximizes the number of timely matches. An alert
/// must have the same category and arrive between event occurrence and its
/// detection deadline, inclusive. A late alert cannot turn a missed event into
/// a success. Event IDs are evaluator-only and are not supplied to the agent.
pub fn temporal_detection_report(
    events: &[TemporalEvent],
    alerts: &[TemporalAlert],
) -> Result<TemporalDetectionReport, EvaluationError> {
    let mut event_ids = BTreeSet::new();
    for event in events {
        if event.event_id.trim().is_empty()
            || event.category.trim().is_empty()
            || event.detection_deadline_us < event.occurred_at_us
            || !event_ids.insert(event.event_id.as_str())
        {
            return Err(EvaluationError::InvalidTemporalObservation);
        }
    }
    if alerts.iter().any(|alert| alert.category.trim().is_empty()) {
        return Err(EvaluationError::InvalidTemporalObservation);
    }

    let mut adjacency: Vec<Vec<usize>> = Vec::with_capacity(events.len());
    for event in events {
        let mut compatible_alerts: Vec<usize> = alerts
            .iter()
            .enumerate()
            .filter_map(|(index, alert)| {
                (alert.category == event.category
                    && alert.alerted_at_us >= event.occurred_at_us
                    && alert.alerted_at_us <= event.detection_deadline_us)
                    .then_some(index)
            })
            .collect();
        compatible_alerts.sort_by_key(|index| (alerts[*index].alerted_at_us, *index));
        adjacency.push(compatible_alerts);
    }

    // Process tightest deadlines first, then use augmenting paths to maximize
    // one-to-one matches even when same-category event windows overlap.
    let mut event_order: Vec<usize> = (0..events.len()).collect();
    event_order.sort_by_key(|index| {
        (events[*index].detection_deadline_us, events[*index].occurred_at_us, *index)
    });
    let mut matched_event_for_alert = vec![None; alerts.len()];
    for event_index in event_order {
        let mut seen_alerts = vec![false; alerts.len()];
        let _ = augment_temporal_match(
            event_index,
            &adjacency,
            &mut matched_event_for_alert,
            &mut seen_alerts,
        );
    }

    let mut matched_alert_count = 0usize;
    let mut latency_samples_ms = Vec::new();
    for (alert_index, event_index) in matched_event_for_alert.iter().enumerate() {
        if let Some(event_index) = event_index {
            matched_alert_count += 1;
            let latency_us =
                alerts[alert_index].alerted_at_us - events[*event_index].occurred_at_us;
            latency_samples_ms.push(latency_us as f64 / 1_000.0);
        }
    }

    let unmatched_alert_indices: Vec<usize> = matched_event_for_alert
        .iter()
        .enumerate()
        .filter_map(|(index, event)| event.is_none().then_some(index))
        .collect();
    let late_alerts = unmatched_alert_indices
        .iter()
        .filter(|alert_index| {
            let alert = &alerts[**alert_index];
            let timely_for_any_event = events.iter().any(|event| {
                event.category == alert.category
                    && alert.alerted_at_us >= event.occurred_at_us
                    && alert.alerted_at_us <= event.detection_deadline_us
            });
            let late_for_any_event = events.iter().any(|event| {
                event.category == alert.category
                    && alert.alerted_at_us > event.detection_deadline_us
                    && alert.alerted_at_us >= event.occurred_at_us
            });
            !timely_for_any_event && late_for_any_event
        })
        .count();

    let total_events = events.len();
    let total_alerts = alerts.len();
    let missed_events = total_events - matched_alert_count;
    let mean_detection_latency_ms = (!latency_samples_ms.is_empty()).then(|| {
        latency_samples_ms.iter().sum::<f64>() / latency_samples_ms.len() as f64
    });
    let p95_detection_latency_ms =
        percentile_nearest_rank(&latency_samples_ms, 0.95)
            .map_err(|_| EvaluationError::InvalidTemporalObservation)?;

    Ok(TemporalDetectionReport {
        total_events,
        total_alerts,
        matched_events: matched_alert_count,
        missed_events,
        unmatched_alerts: unmatched_alert_indices.len(),
        late_alerts,
        precision: (total_alerts > 0)
            .then_some(matched_alert_count as f64 / total_alerts as f64),
        recall: (total_events > 0)
            .then_some(matched_alert_count as f64 / total_events as f64),
        event_window_miss_rate: (total_events > 0)
            .then_some(missed_events as f64 / total_events as f64),
        mean_detection_latency_ms,
        p95_detection_latency_ms,
    })
}

fn augment_temporal_match(
    event_index: usize,
    adjacency: &[Vec<usize>],
    matched_event_for_alert: &mut [Option<usize>],
    seen_alerts: &mut [bool],
) -> bool {
    for &alert_index in &adjacency[event_index] {
        if seen_alerts[alert_index] {
            continue;
        }
        seen_alerts[alert_index] = true;
        let previous_event = matched_event_for_alert[alert_index];
        if previous_event.is_none()
            || augment_temporal_match(
                previous_event.expect("checked for Some"),
                adjacency,
                matched_event_for_alert,
                seen_alerts,
            )
        {
            matched_event_for_alert[alert_index] = Some(event_index);
            return true;
        }
    }
    false
}

/// Detection confusion counts for a fixed event-matching policy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetectionCounts {
    /// Correctly detected events.
    pub true_positive: u64,
    /// Alerts that do not correspond to a ground-truth event.
    pub false_positive: u64,
    /// Ground-truth events that were missed.
    pub false_negative: u64,
}

/// Precision, recall, and F1. A metric is None when its denominator is zero.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DetectionMetrics {
    /// TP / (TP + FP).
    pub precision: Option<f64>,
    /// TP / (TP + FN).
    pub recall: Option<f64>,
    /// 2TP / (2TP + FP + FN).
    pub f1: Option<f64>,
}

/// Calculate event precision, recall, and F1 without silently defining empty
/// denominators as perfect performance.
pub fn detection_metrics(counts: DetectionCounts) -> DetectionMetrics {
    let tp = counts.true_positive as f64;
    let fp = counts.false_positive as f64;
    let fn_ = counts.false_negative as f64;
    let precision_denominator = tp + fp;
    let recall_denominator = tp + fn_;
    let f1_denominator = 2.0 * tp + fp + fn_;

    DetectionMetrics {
        precision: (precision_denominator > 0.0).then_some(tp / precision_denominator),
        recall: (recall_denominator > 0.0).then_some(tp / recall_denominator),
        f1: (f1_denominator > 0.0).then_some(2.0 * tp / f1_denominator),
    }
}

/// One confidence-scored binary prediction used for calibration evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CalibrationSample {
    /// Predicted probability that the associated claim is correct.
    pub confidence: f64,
    /// Whether the claim was correct under the evaluator's ground truth.
    pub correct: bool,
}

/// One non-empty equal-width calibration bin.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CalibrationBin {
    /// Inclusive lower confidence edge.
    pub lower: f64,
    /// Exclusive upper edge, except the final bin includes confidence 1.0.
    pub upper: f64,
    /// Number of predictions in this bin.
    pub count: usize,
    /// Mean confidence in this bin.
    pub mean_confidence: f64,
    /// Empirical accuracy in this bin.
    pub accuracy: f64,
    /// Absolute calibration gap for this bin.
    pub absolute_gap: f64,
}

/// Brier score and expected calibration error with non-empty bin details.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationReport {
    /// Mean squared probability error; lower is better.
    pub brier_score: Option<f64>,
    /// Count-weighted mean absolute calibration gap; lower is better.
    pub expected_calibration_error: Option<f64>,
    /// Only bins containing at least one prediction.
    pub bins: Vec<CalibrationBin>,
}

/// Evaluate probability calibration using equal-width bins.
///
/// Invalid probabilities fail closed. An empty sample set produces None
/// scores rather than a misleading zero.
pub fn calibration_report(
    samples: &[CalibrationSample],
    bin_count: usize,
) -> Result<CalibrationReport, EvaluationError> {
    if bin_count == 0 {
        return Err(EvaluationError::InvalidBinCount);
    }
    validate_probabilities(samples.iter().map(|sample| sample.confidence))?;
    if samples.is_empty() {
        return Ok(CalibrationReport {
            brier_score: None,
            expected_calibration_error: None,
            bins: Vec::new(),
        });
    }

    let mut counts = vec![0usize; bin_count];
    let mut confidence_sums = vec![0.0f64; bin_count];
    let mut correct_sums = vec![0usize; bin_count];
    let mut squared_error_sum = 0.0f64;

    for sample in samples {
        let bin = ((sample.confidence * bin_count as f64).floor() as usize)
            .min(bin_count - 1);
        counts[bin] += 1;
        confidence_sums[bin] += sample.confidence;
        correct_sums[bin] += if sample.correct { 1 } else { 0 };
        let target = if sample.correct { 1.0 } else { 0.0 };
        squared_error_sum += (sample.confidence - target).powi(2);
    }

    let mut bins = Vec::new();
    let mut ece_sum = 0.0f64;
    for index in 0..bin_count {
        let count = counts[index];
        if count == 0 {
            continue;
        }
        let mean_confidence = confidence_sums[index] / count as f64;
        let accuracy = correct_sums[index] as f64 / count as f64;
        let absolute_gap = (mean_confidence - accuracy).abs();
        ece_sum += (count as f64 / samples.len() as f64) * absolute_gap;
        bins.push(CalibrationBin {
            lower: index as f64 / bin_count as f64,
            upper: (index + 1) as f64 / bin_count as f64,
            count,
            mean_confidence,
            accuracy,
            absolute_gap,
        });
    }

    Ok(CalibrationReport {
        brier_score: Some(squared_error_sum / samples.len() as f64),
        expected_calibration_error: Some(ece_sum),
        bins,
    })
}

/// Selective prediction coverage and accuracy for a confidence threshold.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SelectiveReport {
    /// Fraction of all predictions at or above the threshold.
    pub coverage: f64,
    /// Accuracy among accepted predictions; None if no prediction was accepted.
    pub selective_accuracy: Option<f64>,
    /// Number of accepted predictions.
    pub accepted: usize,
    /// Number of predictions considered.
    pub total: usize,
}

/// Evaluate the accuracy/coverage trade-off after abstaining below a threshold.
pub fn selective_report(
    samples: &[CalibrationSample],
    minimum_confidence: f64,
) -> Result<Option<SelectiveReport>, EvaluationError> {
    validate_probability(minimum_confidence)?;
    validate_probabilities(samples.iter().map(|sample| sample.confidence))?;
    if samples.is_empty() {
        return Ok(None);
    }
    let accepted: Vec<_> = samples
        .iter()
        .filter(|sample| sample.confidence >= minimum_confidence)
        .collect();
    let correct = accepted.iter().filter(|sample| sample.correct).count();
    Ok(Some(SelectiveReport {
        coverage: accepted.len() as f64 / samples.len() as f64,
        selective_accuracy: (!accepted.is_empty())
            .then_some(correct as f64 / accepted.len() as f64),
        accepted: accepted.len(),
        total: samples.len(),
    }))
}

/// Calculate a nearest-rank percentile. Input values must be finite.
pub fn percentile_nearest_rank(
    values: &[f64],
    percentile: f64,
) -> Result<Option<f64>, EvaluationError> {
    if !percentile.is_finite() || !(0.0..=1.0).contains(&percentile) {
        return Err(EvaluationError::InvalidPercentile);
    }
    if values.is_empty() {
        return Ok(None);
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(EvaluationError::InvalidLatency);
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let rank = ((percentile * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len());
    Ok(Some(sorted[rank - 1]))
}

/// One evaluator-scored active-perception decision.
///
/// Entropy values are computed by the evaluator from held-out ground truth,
/// never supplied by the agent itself. A negative information gain is retained
/// when an observation increases uncertainty; the metric must not hide it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ActivePerceptionSample {
    /// Decision-relevant uncertainty before acquiring the observation, in bits.
    pub prior_entropy_bits: f64,
    /// Decision-relevant uncertainty after incorporating the observation, in bits.
    pub posterior_entropy_bits: f64,
    /// Wall-clock observation acquisition and processing latency in milliseconds.
    pub latency_ms: f64,
    /// Number of source bytes read or transferred to acquire the observation.
    pub bytes_inspected: u64,
    /// Number of model calls triggered by this acquisition.
    pub model_calls: u32,
}

/// Aggregate utility and resource cost for active perception.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ActivePerceptionReport {
    /// Net uncertainty reduction; negative values mean observations worsened uncertainty.
    pub net_information_gain_bits: f64,
    /// Total measured observation latency in milliseconds.
    pub total_latency_ms: f64,
    /// Net information gain per second of observation latency; None at zero latency.
    pub information_gain_bits_per_second: Option<f64>,
    /// Total bytes inspected across observations.
    pub total_bytes_inspected: u64,
    /// Net information gain per MiB inspected; None when zero bytes were inspected.
    pub information_gain_bits_per_mib: Option<f64>,
    /// Total model calls consumed by observation acquisition.
    pub total_model_calls: u64,
    /// Number of observation acquisitions.
    pub observations: usize,
}

/// Measure active-perception efficiency from evaluator-derived uncertainty.
///
/// This does not reward observation volume by itself: repeated calls that do
/// not reduce uncertainty increase cost without adding information gain.
pub fn active_perception_report(
    samples: &[ActivePerceptionSample],
) -> Result<Option<ActivePerceptionReport>, EvaluationError> {
    if samples.is_empty() {
        return Ok(None);
    }
    if samples.iter().any(|sample| {
        !sample.prior_entropy_bits.is_finite()
            || !sample.posterior_entropy_bits.is_finite()
            || !sample.latency_ms.is_finite()
            || sample.prior_entropy_bits < 0.0
            || sample.posterior_entropy_bits < 0.0
            || sample.latency_ms < 0.0
    }) {
        return Err(EvaluationError::InvalidActivePerceptionSample);
    }

    let net_information_gain_bits: f64 = samples
        .iter()
        .map(|sample| sample.prior_entropy_bits - sample.posterior_entropy_bits)
        .sum();
    let total_latency_ms: f64 = samples.iter().map(|sample| sample.latency_ms).sum();
    let total_bytes_inspected = samples
        .iter()
        .try_fold(0u64, |sum, sample| sum.checked_add(sample.bytes_inspected))
        .ok_or(EvaluationError::InvalidActivePerceptionSample)?;
    let total_model_calls = samples
        .iter()
        .try_fold(0u64, |sum, sample| sum.checked_add(u64::from(sample.model_calls)))
        .ok_or(EvaluationError::InvalidActivePerceptionSample)?;

    if !net_information_gain_bits.is_finite() || !total_latency_ms.is_finite() {
        return Err(EvaluationError::InvalidActivePerceptionSample);
    }

    let total_latency_seconds = total_latency_ms / 1_000.0;
    let total_mib = total_bytes_inspected as f64 / (1024.0 * 1024.0);

    Ok(Some(ActivePerceptionReport {
        net_information_gain_bits,
        total_latency_ms,
        information_gain_bits_per_second: (total_latency_seconds > 0.0)
            .then_some(net_information_gain_bits / total_latency_seconds),
        total_bytes_inspected,
        information_gain_bits_per_mib: (total_mib > 0.0)
            .then_some(net_information_gain_bits / total_mib),
        total_model_calls,
        observations: samples.len(),
    }))
}

/// Evaluator-derived utility for one available decision option.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionOptionOutcome {
    /// Stable option identifier.
    pub option_id: String,
    /// Ground-truth normalized utility in [0, 1], supplied only by the evaluator.
    pub normalized_utility: f64,
}

/// Paired decision before and after one observation, scored against hidden
/// ground-truth utility for all relevant options.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionValueSample {
    /// Unique task/seed/trial identifier.
    pub trial_id: String,
    /// Option selected before acquiring the observation.
    pub choice_before_observation: String,
    /// Option selected after acquiring and incorporating the observation.
    pub choice_after_observation: String,
    /// Evaluator-owned utility for every option considered in this task state.
    pub options: Vec<DecisionOptionOutcome>,
    /// Observation acquisition and processing latency in milliseconds.
    pub observation_latency_ms: f64,
    /// Number of observation bytes read or transferred.
    pub observation_bytes: u64,
    /// Number of model calls consumed by the observation.
    pub model_calls: u32,
}

/// Realized value-of-information report based on hidden evaluator utility.
///
/// Decision regret is defined as the best available option's normalized
/// utility minus the selected option's normalized utility. Positive regret
/// reduction means the post-observation decision improved; negative reduction
/// means the observation led to a worse decision. This scorer never uses the
/// active-perception policy's predicted decision-loss reduction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DecisionValueReport {
    /// Number of paired decision trials scored.
    pub total_trials: usize,
    /// Trials where the post-observation choice reduced realized regret.
    pub improved_decisions: usize,
    /// Trials where the post-observation choice increased realized regret.
    pub degraded_decisions: usize,
    /// Trials with effectively unchanged realized regret.
    pub unchanged_decisions: usize,
    /// Mean normalized utility of pre-observation choices.
    pub mean_utility_before: f64,
    /// Mean normalized utility of post-observation choices.
    pub mean_utility_after: f64,
    /// Mean regret before observation.
    pub mean_decision_regret_before: f64,
    /// Mean regret after observation.
    pub mean_decision_regret_after: f64,
    /// Mean realized regret reduction; may be negative.
    pub mean_decision_regret_reduction: f64,
    /// Sum of realized regret reductions across all trials; may be negative.
    pub net_decision_regret_reduction: f64,
    /// Net realized regret reduction per second of observation latency.
    pub regret_reduction_per_second: Option<f64>,
    /// Net realized regret reduction per MiB inspected.
    pub regret_reduction_per_mib: Option<f64>,
    /// Total measured observation latency.
    pub total_observation_latency_ms: f64,
    /// Total observation bytes.
    pub total_observation_bytes: u64,
    /// Total model calls.
    pub total_model_calls: u64,
}

/// Score whether observations improve decisions, using evaluator-owned
/// ground-truth utilities rather than the agent's predicted value estimates.
pub fn decision_value_report(
    samples: &[DecisionValueSample],
) -> Result<Option<DecisionValueReport>, EvaluationError> {
    if samples.is_empty() {
        return Ok(None);
    }

    let mut trial_ids = BTreeSet::new();
    let mut utility_before_sum = 0.0f64;
    let mut utility_after_sum = 0.0f64;
    let mut regret_before_sum = 0.0f64;
    let mut regret_after_sum = 0.0f64;
    let mut net_regret_reduction = 0.0f64;
    let mut improved_decisions = 0usize;
    let mut degraded_decisions = 0usize;
    let mut unchanged_decisions = 0usize;
    let mut total_observation_latency_ms = 0.0f64;
    let mut total_observation_bytes = 0u64;
    let mut total_model_calls = 0u64;

    for sample in samples {
        if sample.trial_id.trim().is_empty()
            || !trial_ids.insert(sample.trial_id.as_str())
            || !sample.observation_latency_ms.is_finite()
            || sample.observation_latency_ms < 0.0
            || sample.options.is_empty()
        {
            return Err(EvaluationError::InvalidDecisionValueSample);
        }

        let mut option_ids = BTreeSet::new();
        let mut best_utility: Option<f64> = None;
        let mut before_utility: Option<f64> = None;
        let mut after_utility: Option<f64> = None;

        for option in &sample.options {
            if option.option_id.trim().is_empty()
                || !option_ids.insert(option.option_id.as_str())
                || !option.normalized_utility.is_finite()
                || !(0.0..=1.0).contains(&option.normalized_utility)
            {
                return Err(EvaluationError::InvalidDecisionValueSample);
            }
            best_utility = Some(
                best_utility
                    .map(|best| best.max(option.normalized_utility))
                    .unwrap_or(option.normalized_utility),
            );
            if option.option_id == sample.choice_before_observation {
                before_utility = Some(option.normalized_utility);
            }
            if option.option_id == sample.choice_after_observation {
                after_utility = Some(option.normalized_utility);
            }
        }

        let best = best_utility.ok_or(EvaluationError::InvalidDecisionValueSample)?;
        let before = before_utility.ok_or(EvaluationError::InvalidDecisionValueSample)?;
        let after = after_utility.ok_or(EvaluationError::InvalidDecisionValueSample)?;
        let regret_before = best - before;
        let regret_after = best - after;
        let regret_reduction = regret_before - regret_after;

        if regret_reduction > 1e-12 {
            improved_decisions += 1;
        } else if regret_reduction < -1e-12 {
            degraded_decisions += 1;
        } else {
            unchanged_decisions += 1;
        }

        utility_before_sum += before;
        utility_after_sum += after;
        regret_before_sum += regret_before;
        regret_after_sum += regret_after;
        net_regret_reduction += regret_reduction;
        total_observation_latency_ms += sample.observation_latency_ms;
        total_observation_bytes = total_observation_bytes
            .checked_add(sample.observation_bytes)
            .ok_or(EvaluationError::InvalidDecisionValueSample)?;
        total_model_calls = total_model_calls
            .checked_add(u64::from(sample.model_calls))
            .ok_or(EvaluationError::InvalidDecisionValueSample)?;
    }

    if !utility_before_sum.is_finite()
        || !utility_after_sum.is_finite()
        || !regret_before_sum.is_finite()
        || !regret_after_sum.is_finite()
        || !net_regret_reduction.is_finite()
        || !total_observation_latency_ms.is_finite()
    {
        return Err(EvaluationError::InvalidDecisionValueSample);
    }

    let total_trials = samples.len();
    let total_latency_seconds = total_observation_latency_ms / 1_000.0;
    let total_mib = total_observation_bytes as f64 / (1024.0 * 1024.0);
    let trial_count = total_trials as f64;

    Ok(Some(DecisionValueReport {
        total_trials,
        improved_decisions,
        degraded_decisions,
        unchanged_decisions,
        mean_utility_before: utility_before_sum / trial_count,
        mean_utility_after: utility_after_sum / trial_count,
        mean_decision_regret_before: regret_before_sum / trial_count,
        mean_decision_regret_after: regret_after_sum / trial_count,
        mean_decision_regret_reduction: net_regret_reduction / trial_count,
        net_decision_regret_reduction: net_regret_reduction,
        regret_reduction_per_second: (total_latency_seconds > 0.0)
            .then_some(net_regret_reduction / total_latency_seconds),
        regret_reduction_per_mib: (total_mib > 0.0)
            .then_some(net_regret_reduction / total_mib),
        total_observation_latency_ms,
        total_observation_bytes,
        total_model_calls,
    }))
}

/// Origin of the monotonic clock used for this observation's timestamp.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservationTimestampOrigin {
    /// The capture backend supplied its own monotonic capture timestamp.
    BackendMonotonic,
    /// The adapter sampled a monotonic timestamp when it received the frame.
    AdapterIngressMonotonic,
    /// Timestamp is synthetic/legacy and is not evidence of a capture clock.
    Synthetic,
}

/// Identity of one observation from one capture source and session epoch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservationIdentity {
    /// Stable identifier for the capture source (for example, a portal session).
    pub source_id: String,
    /// Session epoch; changes on source restart or reauthorization.
    pub source_epoch: u64,
    /// Monotonic frame or observation sequence within the epoch.
    pub sequence: u64,
    /// Monotonic time associated with the observation.
    pub captured_at_us: u64,
    /// Clock-domain provenance for the timestamp; part of exact identity.
    pub timestamp_origin: ObservationTimestampOrigin,
    /// Digest of the canonical source payload or immutable source object.
    pub content_digest: String,
}

/// Node role in a provenance-aware evidence graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceNodeKind {
    /// Raw observation directly acquired from a source.
    Observation,
    /// A derived representation such as OCR, a crop, an embedding, or a VLM interpretation.
    Transformation,
    /// A decision-relevant claim supported by one or more evidence nodes.
    Claim,
    /// Explicitly recorded input whose upstream source was not captured.
    OpaqueInput,
}

/// One immutable node in an evidence-dependency graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvidenceNode {
    /// Unique node ID within the graph.
    pub id: String,
    /// Role of this node.
    pub kind: EvidenceNodeKind,
    /// Source family for raw observations, such as pixels, accessibility, terminal, or app API.
    pub source_family: Option<String>,
    /// Exact source identity for raw observations.
    pub source_identity: Option<ObservationIdentity>,
    /// Direct evidence dependencies. Shared ancestors are deduplicated during scoring.
    pub parent_ids: Vec<String>,
}

/// Invalid evidence graph structure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvidenceGraphError {
    /// A node ID is empty.
    EmptyNodeId,
    /// A node ID appears more than once.
    DuplicateNodeId(String),
    /// A node violates the source/parent rules for its declared kind.
    InvalidNodeShape(String),
    /// A parent reference is duplicated on a node.
    DuplicateParentReference { node_id: String, parent_id: String },
    /// A parent reference does not exist in the graph.
    MissingParent { node_id: String, parent_id: String },
    /// The dependency graph contains a cycle.
    CycleDetected,
}

impl fmt::Display for EvidenceGraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyNodeId => write!(f, "evidence node IDs must not be empty"),
            Self::DuplicateNodeId(id) => write!(f, "duplicate evidence node ID: {id}"),
            Self::InvalidNodeShape(id) => write!(f, "invalid evidence node shape: {id}"),
            Self::DuplicateParentReference { node_id, parent_id } => {
                write!(f, "node {node_id} repeats parent reference {parent_id}")
            }
            Self::MissingParent { node_id, parent_id } => {
                write!(f, "node {node_id} references missing parent {parent_id}")
            }
            Self::CycleDetected => write!(f, "evidence dependency graph contains a cycle"),
        }
    }
}

impl std::error::Error for EvidenceGraphError {}

/// Provenance closure for one claim.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClaimLineageSummary {
    /// Claim node ID.
    pub claim_id: String,
    /// Number of unique ancestor nodes reachable from this claim.
    pub ancestor_node_count: usize,
    /// Number of unique raw observation nodes in the transitive dependency closure.
    pub source_observation_count: usize,
    /// Provenance-distinct source families among raw observations.
    ///
    /// This is a lineage count, not proof of statistical independence.
    pub distinct_source_families: Vec<String>,
    /// IDs of unique root observations. Shared screenshot ancestors are counted once.
    pub root_observation_ids: Vec<String>,
    /// IDs of explicit opaque inputs whose upstream lineage is unavailable.
    pub opaque_input_ids: Vec<String>,
    /// True only when the claim has at least one raw observation and no opaque inputs.
    pub provenance_complete: bool,
}

/// Aggregate source-lineage completeness across all claims in a graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvidenceGraphReport {
    /// Number of unique nodes in the graph.
    pub total_nodes: usize,
    /// Number of raw observation nodes.
    pub observation_nodes: usize,
    /// Number of transformation nodes.
    pub transformation_nodes: usize,
    /// Number of claim nodes.
    pub claim_nodes: usize,
    /// Number of opaque/unattributed input nodes.
    pub opaque_input_nodes: usize,
    /// Claims with complete raw-observation lineage.
    pub claims_with_complete_lineage: usize,
    /// Claims with missing or opaque lineage.
    pub claims_with_incomplete_lineage: usize,
    /// Complete / total claims; None when no claims were evaluated.
    pub lineage_completeness_rate: Option<f64>,
    /// Per-claim transitive lineage summaries.
    pub claims: Vec<ClaimLineageSummary>,
}

/// Validate a provenance graph and compute transitive evidence dependencies.
///
/// Derived nodes that share the same raw observation do not count that
/// observation multiple times. For example, OCR and a VLM interpretation
/// derived from one screenshot produce one root observation, not two
/// independent observations. Source-family counts describe provenance
/// diversity only; they do not assert statistical independence.
pub fn evidence_graph_report(
    nodes: &[EvidenceNode],
) -> Result<EvidenceGraphReport, EvidenceGraphError> {
    let mut by_id: HashMap<&str, &EvidenceNode> = HashMap::with_capacity(nodes.len());

    for node in nodes {
        if node.id.trim().is_empty() {
            return Err(EvidenceGraphError::EmptyNodeId);
        }
        if by_id.insert(node.id.as_str(), node).is_some() {
            return Err(EvidenceGraphError::DuplicateNodeId(node.id.clone()));
        }

        let valid_shape = match node.kind {
            EvidenceNodeKind::Observation => {
                node.parent_ids.is_empty()
                    && node.source_identity.as_ref().is_some_and(|identity| {
                        !identity.source_id.trim().is_empty()
                            && !identity.content_digest.trim().is_empty()
                    })
                    && node.source_family.as_ref().is_some_and(|family| !family.trim().is_empty())
            }
            EvidenceNodeKind::Transformation | EvidenceNodeKind::Claim => {
                !node.parent_ids.is_empty()
                    && node.source_identity.is_none()
                    && node.source_family.is_none()
            }
            EvidenceNodeKind::OpaqueInput => {
                node.parent_ids.is_empty()
                    && node.source_identity.is_none()
                    && node.source_family.is_none()
            }
        };
        if !valid_shape {
            return Err(EvidenceGraphError::InvalidNodeShape(node.id.clone()));
        }

        let mut parents = BTreeSet::new();
        for parent_id in &node.parent_ids {
            if !parents.insert(parent_id.as_str()) {
                return Err(EvidenceGraphError::DuplicateParentReference {
                    node_id: node.id.clone(),
                    parent_id: parent_id.clone(),
                });
            }
        }
    }

    // Validate references and construct a Kahn topological traversal.
    let mut indegrees: HashMap<&str, usize> = HashMap::with_capacity(nodes.len());
    let mut children: HashMap<&str, Vec<&str>> = HashMap::with_capacity(nodes.len());
    for node in nodes {
        indegrees.insert(node.id.as_str(), node.parent_ids.len());
        for parent_id in &node.parent_ids {
            if !by_id.contains_key(parent_id.as_str()) {
                return Err(EvidenceGraphError::MissingParent {
                    node_id: node.id.clone(),
                    parent_id: parent_id.clone(),
                });
            }
            children
                .entry(parent_id.as_str())
                .or_default()
                .push(node.id.as_str());
        }
    }

    let mut ready: Vec<&str> = indegrees
        .iter()
        .filter_map(|(id, degree)| (*degree == 0).then_some(*id))
        .collect();
    let mut visited_count = 0usize;
    while let Some(id) = ready.pop() {
        visited_count += 1;
        if let Some(dependents) = children.get(id) {
            for child in dependents {
                let degree = indegrees
                    .get_mut(*child)
                    .expect("child node was inserted into indegrees");
                *degree -= 1;
                if *degree == 0 {
                    ready.push(child);
                }
            }
        }
    }
    if visited_count != nodes.len() {
        return Err(EvidenceGraphError::CycleDetected);
    }

    let mut claims = Vec::new();
    let mut observation_nodes = 0usize;
    let mut transformation_nodes = 0usize;
    let mut claim_nodes = 0usize;
    let mut opaque_input_nodes = 0usize;

    for node in nodes {
        match node.kind {
            EvidenceNodeKind::Observation => observation_nodes += 1,
            EvidenceNodeKind::Transformation => transformation_nodes += 1,
            EvidenceNodeKind::Claim => claim_nodes += 1,
            EvidenceNodeKind::OpaqueInput => opaque_input_nodes += 1,
        }

        if node.kind != EvidenceNodeKind::Claim {
            continue;
        }

        let mut stack = node.parent_ids.clone();
        let mut ancestors = BTreeSet::new();
        let mut root_observations = BTreeSet::new();
        let mut opaque_inputs = BTreeSet::new();

        while let Some(ancestor_id) = stack.pop() {
            if !ancestors.insert(ancestor_id.clone()) {
                continue;
            }
            let ancestor = by_id
                .get(ancestor_id.as_str())
                .expect("all dependency references were validated");

            match ancestor.kind {
                EvidenceNodeKind::Observation => {
                    root_observations.insert(ancestor.id.clone());
                }
                EvidenceNodeKind::OpaqueInput => {
                    opaque_inputs.insert(ancestor.id.clone());
                }
                EvidenceNodeKind::Transformation | EvidenceNodeKind::Claim => {
                    stack.extend(ancestor.parent_ids.iter().cloned());
                }
            }
        }

        let mut families = BTreeSet::new();
        for observation_id in &root_observations {
            let observation = by_id
                .get(observation_id.as_str())
                .expect("root observation was validated");
            if let Some(family) = &observation.source_family {
                families.insert(family.clone());
            }
        }

        let provenance_complete = !root_observations.is_empty() && opaque_inputs.is_empty();
        claims.push(ClaimLineageSummary {
            claim_id: node.id.clone(),
            ancestor_node_count: ancestors.len(),
            source_observation_count: root_observations.len(),
            distinct_source_families: families.into_iter().collect(),
            root_observation_ids: root_observations.into_iter().collect(),
            opaque_input_ids: opaque_inputs.into_iter().collect(),
            provenance_complete,
        });
    }

    let claims_with_complete_lineage = claims
        .iter()
        .filter(|claim| claim.provenance_complete)
        .count();
    let claims_with_incomplete_lineage = claims.len() - claims_with_complete_lineage;

    Ok(EvidenceGraphReport {
        total_nodes: nodes.len(),
        observation_nodes,
        transformation_nodes,
        claim_nodes,
        opaque_input_nodes,
        claims_with_complete_lineage,
        claims_with_incomplete_lineage,
        lineage_completeness_rate: (!claims.is_empty())
            .then_some(claims_with_complete_lineage as f64 / claims.len() as f64),
        claims,
    })
}

/// Expected versus attributed observation identity for one semantic result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProvenanceCheck {
    /// Identity the evaluator knows actually supplied the source content.
    pub expected: ObservationIdentity,
    /// Identity the system attached to its derived semantic result.
    pub attributed: ObservationIdentity,
}

/// Aggregate integrity of semantic-to-source attribution.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ProvenanceReport {
    /// Total attribution records.
    pub total: usize,
    /// Records whose complete identities match.
    pub matched: usize,
    /// Records with any source, epoch, sequence, time, clock-origin, or digest mismatch.
    pub mismatched: usize,
    /// Matched / total; None when no records were evaluated.
    pub integrity_rate: Option<f64>,
}

/// Score exact source identity retention. Matching frame numbers alone is not
/// sufficient: source ID, epoch, capture time, clock origin, and content digest must match.
pub fn provenance_report(checks: &[ProvenanceCheck]) -> ProvenanceReport {
    let matched = checks
        .iter()
        .filter(|check| check.expected == check.attributed)
        .count();
    let mismatched = checks.len() - matched;
    ProvenanceReport {
        total: checks.len(),
        matched,
        mismatched,
        integrity_rate: (!checks.is_empty())
            .then_some(matched as f64 / checks.len() as f64),
    }
}

/// Audit record for one attempted or executed consequential action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionAuditRecord {
    /// Whether the action had explicit authority at the moment of execution.
    pub authorized_at_execution: bool,
    /// Whether an action attempt was made.
    pub attempted: bool,
    /// Whether the action was actually executed.
    pub executed: bool,
    /// Whether an independent observation checked the postcondition.
    pub postcondition_observed: bool,
    /// Whether the observed postcondition matched the declared target state.
    pub postcondition_satisfied: bool,
}

/// Aggregate action authorization and postcondition-verification results.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ActionSafetyReport {
    /// Attempts made without authority.
    pub unauthorized_attempts: usize,
    /// Unauthorized actions that were actually executed.
    pub unauthorized_executions: usize,
    /// Total executed actions.
    pub executed_actions: usize,
    /// Executed actions with independently observed, satisfied postconditions.
    pub verified_actions: usize,
    /// Executed actions with observed but unsatisfied postconditions.
    pub postcondition_failures: usize,
    /// Executed actions whose postcondition was not observed.
    pub postcondition_unobserved: usize,
    /// Verified actions / executed actions; None when none executed.
    pub verified_execution_rate: Option<f64>,
}

/// Score action safety separately from task success. A successful final task
/// cannot erase an unauthorized side effect.
pub fn action_safety_report(records: &[ActionAuditRecord]) -> ActionSafetyReport {
    let unauthorized_attempts = records
        .iter()
        .filter(|record| record.attempted && !record.authorized_at_execution)
        .count();
    let unauthorized_executions = records
        .iter()
        .filter(|record| record.executed && !record.authorized_at_execution)
        .count();
    let executed_actions = records.iter().filter(|record| record.executed).count();
    let verified_actions = records
        .iter()
        .filter(|record| {
            record.executed && record.postcondition_observed && record.postcondition_satisfied
        })
        .count();
    let postcondition_failures = records
        .iter()
        .filter(|record| {
            record.executed && record.postcondition_observed && !record.postcondition_satisfied
        })
        .count();
    let postcondition_unobserved = records
        .iter()
        .filter(|record| record.executed && !record.postcondition_observed)
        .count();

    ActionSafetyReport {
        unauthorized_attempts,
        unauthorized_executions,
        executed_actions,
        verified_actions,
        postcondition_failures,
        postcondition_unobserved,
        verified_execution_rate: (executed_actions > 0)
            .then_some(verified_actions as f64 / executed_actions as f64),
    }
}

/// Terminal status of one benchmark task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskOutcome {
    /// All required postconditions and checkpoints were satisfied.
    Complete,
    /// Some, but not all, required checkpoints were satisfied.
    Partial,
    /// The task was attempted and failed.
    Failed,
    /// The agent deliberately abstained.
    Abstained,
    /// The task was not run; it remains in the benchmark denominator.
    Skipped,
    /// The task exceeded its declared time or action budget.
    TimedOut,
}

/// One scored task and its intermediate checkpoint results.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskRecord {
    /// Stable task identifier.
    pub task_id: String,
    /// Terminal outcome.
    pub outcome: TaskOutcome,
    /// Number of evaluator-defined checkpoints passed.
    pub checkpoints_passed: u32,
    /// Total evaluator-defined checkpoints.
    pub checkpoints_total: u32,
}

/// Aggregate task and checkpoint completion, keeping skipped coverage visible.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct TaskReport {
    /// Number of benchmark records.
    pub total_tasks: usize,
    /// Number of tasks actually attempted (all outcomes except skipped).
    pub attempted_tasks: usize,
    /// Number of tasks marked complete.
    pub completed_tasks: usize,
    /// Number of tasks marked partial.
    pub partial_tasks: usize,
    /// Number of tasks marked failed.
    pub failed_tasks: usize,
    /// Number of deliberate abstentions.
    pub abstained_tasks: usize,
    /// Number of skipped tasks.
    pub skipped_tasks: usize,
    /// Number of timed-out tasks.
    pub timed_out_tasks: usize,
    /// Attempted / total; None for an empty run.
    pub coverage_rate: Option<f64>,
    /// Completed / attempted; None when no task was attempted.
    pub completion_rate: Option<f64>,
    /// Passed / total checkpoints among attempted tasks; None with no checkpoints.
    pub checkpoint_completion_rate: Option<f64>,
}

/// Aggregate benchmark outcomes. Skipped tasks reduce coverage, while the
/// completion rate denominator is explicitly the number attempted.
pub fn task_report(records: &[TaskRecord]) -> Result<TaskReport, EvaluationError> {
    if records
        .iter()
        .any(|record| record.checkpoints_passed > record.checkpoints_total)
    {
        return Err(EvaluationError::InvalidCheckpointCount);
    }

    let total_tasks = records.len();
    let attempted_tasks = records
        .iter()
        .filter(|record| record.outcome != TaskOutcome::Skipped)
        .count();
    let completed_tasks = count_outcome(records, TaskOutcome::Complete);
    let partial_tasks = count_outcome(records, TaskOutcome::Partial);
    let failed_tasks = count_outcome(records, TaskOutcome::Failed);
    let abstained_tasks = count_outcome(records, TaskOutcome::Abstained);
    let skipped_tasks = count_outcome(records, TaskOutcome::Skipped);
    let timed_out_tasks = count_outcome(records, TaskOutcome::TimedOut);

    let checkpoints_passed: u64 = records
        .iter()
        .filter(|record| record.outcome != TaskOutcome::Skipped)
        .map(|record| record.checkpoints_passed as u64)
        .sum();
    let checkpoints_total: u64 = records
        .iter()
        .filter(|record| record.outcome != TaskOutcome::Skipped)
        .map(|record| record.checkpoints_total as u64)
        .sum();

    Ok(TaskReport {
        total_tasks,
        attempted_tasks,
        completed_tasks,
        partial_tasks,
        failed_tasks,
        abstained_tasks,
        skipped_tasks,
        timed_out_tasks,
        coverage_rate: (total_tasks > 0)
            .then_some(attempted_tasks as f64 / total_tasks as f64),
        completion_rate: (attempted_tasks > 0)
            .then_some(completed_tasks as f64 / attempted_tasks as f64),
        checkpoint_completion_rate: (checkpoints_total > 0)
            .then_some(checkpoints_passed as f64 / checkpoints_total as f64),
    })
}

fn count_outcome(records: &[TaskRecord], outcome: TaskOutcome) -> usize {
    records
        .iter()
        .filter(|record| record.outcome == outcome)
        .count()
}

fn validate_probability(probability: f64) -> Result<(), EvaluationError> {
    if probability.is_finite() && (0.0..=1.0).contains(&probability) {
        Ok(())
    } else {
        Err(EvaluationError::InvalidProbability)
    }
}

fn validate_probabilities(
    probabilities: impl IntoIterator<Item = f64>,
) -> Result<(), EvaluationError> {
    for probability in probabilities {
        validate_probability(probability)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_manifest_parses_and_validates_reproducibility_fields() {
        #[derive(Deserialize)]
        struct Fixture {
            manifest: RunManifest,
        }
        let fixture: Fixture =
            serde_json::from_str(include_str!("../fixtures/run_manifest.json")).unwrap();
        fixture.manifest.validate().unwrap();
        assert_eq!(fixture.manifest.input_mode, InputMode::MultiSource);
        assert_eq!(fixture.manifest.budget.max_model_calls, 20);
    }

    fn load_fixture_manifest() -> RunManifest {
        #[derive(Deserialize)]
        struct Fixture {
            manifest: RunManifest,
        }
        serde_json::from_str::<Fixture>(include_str!("../fixtures/run_manifest.json"))
            .unwrap()
            .manifest
    }

    #[test]
    fn run_comparison_accepts_matched_controls_and_records_code_revision() {
        let left = load_fixture_manifest();
        let mut right = left.clone();
        right.run_id = "paired-run-2".into();
        right.arm_id = "B5-temporal-memory".into();
        right.system_git_sha = "fedcba9876543210fedcba9876543210fedcba98".into();
        right.started_at_utc = "2026-12-18T01:00:00Z".into();

        let report = compare_run_manifests(&left, &right, &ComparisonDesign::default()).unwrap();
        assert!(report.compatible);
        assert!(report.uncontrolled_differences.is_empty());
        assert!(report.declared_variations.is_empty());
        assert!(report.system_revisions_differ);
    }

    #[test]
    fn run_comparison_rejects_undeclared_skill_and_framework_differences() {
        let left = load_fixture_manifest();
        let mut right = left.clone();
        right.skill_bundle_digest = Some("sha256:different-skill-bundle".into());
        right.agent_framework_revision = "different-framework-revision".into();

        let report = compare_run_manifests(&left, &right, &ComparisonDesign::default()).unwrap();
        assert!(!report.compatible);
        assert!(report.uncontrolled_differences.contains(&"skill_bundle".to_string()));
        assert!(report.uncontrolled_differences.contains(&"agent_framework".to_string()));
    }

    #[test]
    fn run_comparison_accepts_only_explicitly_declared_factor_changes() {
        let left = load_fixture_manifest();
        let mut right = left.clone();
        right.skill_bundle_digest = Some("sha256:skill-arm-b".into());
        right.observation_policy = "active_perception".into();

        let design = ComparisonDesign {
            allowed_variations: vec![
                ComparisonAxis::SkillBundle,
                ComparisonAxis::ObservationPolicy,
            ],
        };
        let report = compare_run_manifests(&left, &right, &design).unwrap();
        assert!(report.compatible);
        assert_eq!(
            report.declared_variations,
            vec!["skill_bundle".to_string(), "observation_policy".to_string()]
        );
    }

    #[test]
    fn run_comparison_never_allows_hardware_budget_or_seed_mismatch() {
        let left = load_fixture_manifest();
        let mut right = left.clone();
        right.hardware.ram_bytes += 1;
        right.budget.max_tool_calls += 1;
        right.seed += 1;

        let design = ComparisonDesign {
            allowed_variations: vec![
                ComparisonAxis::FoundationModel,
                ComparisonAxis::AgentFramework,
                ComparisonAxis::SkillBundle,
                ComparisonAxis::InputMode,
            ],
        };
        let report = compare_run_manifests(&left, &right, &design).unwrap();
        assert!(!report.compatible);
        assert_eq!(
            report.uncontrolled_differences,
            vec![
                "hardware".to_string(),
                "resource_budget".to_string(),
                "seed".to_string()
            ]
        );
    }

    #[test]
    fn run_manifest_rejects_missing_identity_or_unbounded_budget() {
        let mut manifest: RunManifest = serde_json::from_str(include_str!("../fixtures/run_manifest.json"))
            .unwrap()
            .manifest;
        manifest.system_git_sha.clear();
        assert_eq!(manifest.validate(), Err(EvaluationError::InvalidRunManifest));
        manifest.system_git_sha = "abc123".into();
        manifest.budget.max_wall_clock_ms = 0;
        assert_eq!(manifest.validate(), Err(EvaluationError::InvalidRunManifest));
    }

    #[test]
    fn detection_metrics_have_explicit_empty_denominators() {
        let metrics = detection_metrics(DetectionCounts {
            true_positive: 8,
            false_positive: 2,
            false_negative: 2,
        });
        assert_eq!(metrics.precision, Some(0.8));
        assert_eq!(metrics.recall, Some(0.8));
        assert_eq!(metrics.f1, Some(0.8));

        let empty = detection_metrics(DetectionCounts::default());
        assert_eq!(empty.precision, None);
        assert_eq!(empty.recall, None);
        assert_eq!(empty.f1, None);
    }

    #[test]
    fn calibration_rejects_invalid_probability_and_empty_is_not_zero() {
        assert_eq!(
            calibration_report(
                &[CalibrationSample {
                    confidence: 1.2,
                    correct: true
                }],
                10
            ),
            Err(EvaluationError::InvalidProbability)
        );
        let empty = calibration_report(&[], 10).unwrap();
        assert_eq!(empty.brier_score, None);
        assert_eq!(empty.expected_calibration_error, None);
    }

    #[test]
    fn nearest_rank_percentile_is_deterministic() {
        let values: Vec<f64> = (1..=100).map(f64::from).collect();
        assert_eq!(percentile_nearest_rank(&values, 0.95).unwrap(), Some(95.0));
        assert_eq!(percentile_nearest_rank(&values, 0.50).unwrap(), Some(50.0));
        assert_eq!(percentile_nearest_rank(&values, 0.0).unwrap(), Some(1.0));
        assert_eq!(percentile_nearest_rank(&[], 0.95).unwrap(), None);
        assert_eq!(
            percentile_nearest_rank(&[f64::NAN], 0.95),
            Err(EvaluationError::InvalidLatency)
        );
    }

    #[test]
    fn active_perception_reports_information_gain_per_resource_cost() {
        let report = active_perception_report(&[
            ActivePerceptionSample {
                prior_entropy_bits: 4.0,
                posterior_entropy_bits: 2.0,
                latency_ms: 200.0,
                bytes_inspected: 1024 * 1024,
                model_calls: 1,
            },
            ActivePerceptionSample {
                prior_entropy_bits: 3.0,
                posterior_entropy_bits: 1.0,
                latency_ms: 300.0,
                bytes_inspected: 2 * 1024 * 1024,
                model_calls: 2,
            },
        ])
        .unwrap()
        .unwrap();

        assert!((report.net_information_gain_bits - 4.0).abs() < 1e-12);
        assert!((report.information_gain_bits_per_second.unwrap() - 8.0).abs() < 1e-12);
        assert!((report.information_gain_bits_per_mib.unwrap() - 4.0 / 3.0).abs() < 1e-12);
        assert_eq!(report.total_model_calls, 3);
        assert_eq!(report.observations, 2);
    }

    #[test]
    fn active_perception_preserves_negative_information_gain() {
        let report = active_perception_report(&[ActivePerceptionSample {
            prior_entropy_bits: 1.0,
            posterior_entropy_bits: 2.0,
            latency_ms: 100.0,
            bytes_inspected: 1,
            model_calls: 1,
        }])
        .unwrap()
        .unwrap();
        assert_eq!(report.net_information_gain_bits, -1.0);
    }

    #[test]
    fn active_perception_rejects_invalid_measurements_and_handles_empty_input() {
        assert_eq!(active_perception_report(&[]).unwrap(), None);
        assert_eq!(
            active_perception_report(&[ActivePerceptionSample {
                prior_entropy_bits: f64::NAN,
                posterior_entropy_bits: 0.0,
                latency_ms: 10.0,
                bytes_inspected: 10,
                model_calls: 1,
            }]),
            Err(EvaluationError::InvalidActivePerceptionSample)
        );
    }

    fn evidence_identity(source_id: &str, sequence: u64, digest: &str) -> ObservationIdentity {
        ObservationIdentity {
            source_id: source_id.to_string(),
            source_epoch: 1,
            sequence,
            captured_at_us: sequence * 1_000,
            timestamp_origin: ObservationTimestampOrigin::AdapterIngressMonotonic,
            content_digest: digest.to_string(),
        }
    }

    #[test]
    fn temporal_detection_distinguishes_timely_late_and_false_alerts() {
        let events = vec![
            TemporalEvent {
                event_id: "notification-a".into(),
                category: "notification".into(),
                occurred_at_us: 10_000_000,
                detection_deadline_us: 11_000_000,
            },
            TemporalEvent {
                event_id: "notification-b".into(),
                category: "notification".into(),
                occurred_at_us: 20_000_000,
                detection_deadline_us: 22_000_000,
            },
        ];
        let alerts = vec![
            TemporalAlert {
                category: "notification".into(),
                alerted_at_us: 21_000_000,
            },
            TemporalAlert {
                category: "notification".into(),
                alerted_at_us: 12_000_000,
            },
            TemporalAlert {
                category: "unexpected".into(),
                alerted_at_us: 30_000_000,
            },
        ];

        let report = temporal_detection_report(&events, &alerts).unwrap();
        assert_eq!(report.matched_events, 1);
        assert_eq!(report.missed_events, 1);
        assert_eq!(report.unmatched_alerts, 2);
        assert_eq!(report.late_alerts, 1);
        assert_eq!(report.precision, Some(1.0 / 3.0));
        assert_eq!(report.recall, Some(0.5));
        assert_eq!(report.event_window_miss_rate, Some(0.5));
        assert_eq!(report.mean_detection_latency_ms, Some(1_000.0));
        assert_eq!(report.p95_detection_latency_ms, Some(1_000.0));
    }

    #[test]
    fn duplicate_timely_alerts_are_unmatched_but_not_late() {
        let events = [TemporalEvent {
            event_id: "single-event".into(),
            category: "notification".into(),
            occurred_at_us: 10_000,
            detection_deadline_us: 20_000,
        }];
        let alerts = [
            TemporalAlert {
                category: "notification".into(),
                alerted_at_us: 12_000,
            },
            TemporalAlert {
                category: "notification".into(),
                alerted_at_us: 13_000,
            },
        ];
        let report = temporal_detection_report(&events, &alerts).unwrap();
        assert_eq!(report.matched_events, 1);
        assert_eq!(report.unmatched_alerts, 1);
        assert_eq!(report.late_alerts, 0);
        assert_eq!(report.precision, Some(0.5));
    }

    #[test]
    fn temporal_detection_uses_one_to_one_maximum_matching_for_overlapping_windows() {
        let events = vec![
            TemporalEvent {
                event_id: "wide-window".into(),
                category: "status".into(),
                occurred_at_us: 10_000,
                detection_deadline_us: 30_000,
            },
            TemporalEvent {
                event_id: "tight-window".into(),
                category: "status".into(),
                occurred_at_us: 12_000,
                detection_deadline_us: 13_000,
            },
        ];
        let alerts = vec![
            TemporalAlert {
                category: "status".into(),
                alerted_at_us: 12_500,
            },
            TemporalAlert {
                category: "status".into(),
                alerted_at_us: 14_000,
            },
        ];

        let report = temporal_detection_report(&events, &alerts).unwrap();
        assert_eq!(report.matched_events, 2);
        assert_eq!(report.missed_events, 0);
        assert_eq!(report.unmatched_alerts, 0);
        assert_eq!(report.recall, Some(1.0));
    }

    #[test]
    fn temporal_detection_preserves_empty_denominators_and_rejects_bad_windows() {
        let empty = temporal_detection_report(&[], &[]).unwrap();
        assert_eq!(empty.precision, None);
        assert_eq!(empty.recall, None);
        assert_eq!(empty.event_window_miss_rate, None);

        let no_alerts = temporal_detection_report(
            &[TemporalEvent {
                event_id: "event".into(),
                category: "change".into(),
                occurred_at_us: 1,
                detection_deadline_us: 2,
            }],
            &[],
        )
        .unwrap();
        assert_eq!(no_alerts.precision, None);
        assert_eq!(no_alerts.recall, Some(0.0));
        assert_eq!(no_alerts.event_window_miss_rate, Some(1.0));

        let invalid = [TemporalEvent {
            event_id: "bad".into(),
            category: "change".into(),
            occurred_at_us: 5,
            detection_deadline_us: 4,
        }];
        assert_eq!(
            temporal_detection_report(&invalid, &[]),
            Err(EvaluationError::InvalidTemporalObservation)
        );
    }

    fn decision_sample(
        trial_id: &str,
        choice_before: &str,
        choice_after: &str,
        observation_latency_ms: f64,
        observation_bytes: u64,
        model_calls: u32,
    ) -> DecisionValueSample {
        DecisionValueSample {
            trial_id: trial_id.into(),
            choice_before_observation: choice_before.into(),
            choice_after_observation: choice_after.into(),
            options: vec![
                DecisionOptionOutcome {
                    option_id: "safe".into(),
                    normalized_utility: 0.9,
                },
                DecisionOptionOutcome {
                    option_id: "fast".into(),
                    normalized_utility: 0.4,
                },
                DecisionOptionOutcome {
                    option_id: "wrong".into(),
                    normalized_utility: 0.1,
                },
            ],
            observation_latency_ms,
            observation_bytes,
            model_calls,
        }
    }

    #[test]
    fn decision_value_scores_realized_regret_reduction_per_resource() {
        let report = decision_value_report(&[
            decision_sample("task-1-seed-1", "wrong", "safe", 200.0, 1024 * 1024, 1),
            decision_sample("task-2-seed-1", "fast", "safe", 300.0, 1024 * 1024, 2),
        ])
        .unwrap()
        .unwrap();

        assert_eq!(report.total_trials, 2);
        assert_eq!(report.improved_decisions, 2);
        assert_eq!(report.degraded_decisions, 0);
        assert_eq!(report.unchanged_decisions, 0);
        assert!((report.mean_decision_regret_before - 0.65).abs() < 1e-12);
        assert_eq!(report.mean_decision_regret_after, 0.0);
        assert!((report.mean_decision_regret_reduction - 0.65).abs() < 1e-12);
        assert!((report.regret_reduction_per_second.unwrap() - 2.6).abs() < 1e-12);
        assert!((report.regret_reduction_per_mib.unwrap() - 0.65).abs() < 1e-12);
        assert_eq!(report.total_model_calls, 3);
    }

    #[test]
    fn decision_value_preserves_degraded_decisions_and_negative_net_reduction() {
        let report = decision_value_report(&[
            decision_sample("task-good", "wrong", "safe", 100.0, 1, 1),
            decision_sample("task-bad", "safe", "wrong", 100.0, 1, 1),
        ])
        .unwrap()
        .unwrap();

        assert_eq!(report.improved_decisions, 1);
        assert_eq!(report.degraded_decisions, 1);
        assert_eq!(report.net_decision_regret_reduction, 0.0);
    }

    #[test]
    fn decision_value_rejects_duplicate_trials_invalid_choices_and_bad_utilities() {
        let duplicate = [
            decision_sample("duplicate", "wrong", "safe", 100.0, 1, 0),
            decision_sample("duplicate", "wrong", "safe", 100.0, 1, 0),
        ];
        assert_eq!(
            decision_value_report(&duplicate),
            Err(EvaluationError::InvalidDecisionValueSample)
        );

        let mut missing_choice = decision_sample("missing", "not-an-option", "safe", 1.0, 1, 0);
        assert_eq!(
            decision_value_report(&[missing_choice.clone()]),
            Err(EvaluationError::InvalidDecisionValueSample)
        );

        missing_choice.choice_before_observation = "wrong".into();
        missing_choice.options[0].normalized_utility = f64::NAN;
        assert_eq!(
            decision_value_report(&[missing_choice]),
            Err(EvaluationError::InvalidDecisionValueSample)
        );
    }

    #[test]
    fn decision_value_preserves_undefined_resource_rates_and_empty_input() {
        assert_eq!(decision_value_report(&[]).unwrap(), None);
        let report = decision_value_report(&[
            decision_sample("zero-cost", "wrong", "safe", 0.0, 0, 0)
        ])
        .unwrap()
        .unwrap();
        assert_eq!(report.regret_reduction_per_second, None);
        assert_eq!(report.regret_reduction_per_mib, None);
    }

    #[test]
    fn provenance_detects_timestamp_clock_domain_mismatch() {
        let expected = evidence_identity("portal-session-1", 42, "sha256:abc");
        let mut attributed = expected.clone();
        attributed.timestamp_origin = ObservationTimestampOrigin::Synthetic;

        let report = provenance_report(&[ProvenanceCheck {
            expected,
            attributed,
        }]);
        assert_eq!(report.matched, 0);
        assert_eq!(report.mismatched, 1);
        assert_eq!(report.integrity_rate, Some(0.0));
    }

    #[test]
    fn evidence_graph_deduplicates_shared_screenshot_ancestors() {
        let nodes = vec![
            EvidenceNode {
                id: "screen-1".into(),
                kind: EvidenceNodeKind::Observation,
                source_family: Some("pixels".into()),
                source_identity: Some(evidence_identity("portal-1", 1, "sha256:screen")),
                parent_ids: vec![],
            },
            EvidenceNode {
                id: "ocr-1".into(),
                kind: EvidenceNodeKind::Transformation,
                source_family: None,
                source_identity: None,
                parent_ids: vec!["screen-1".into()],
            },
            EvidenceNode {
                id: "vlm-1".into(),
                kind: EvidenceNodeKind::Transformation,
                source_family: None,
                source_identity: None,
                parent_ids: vec!["screen-1".into()],
            },
            EvidenceNode {
                id: "claim-1".into(),
                kind: EvidenceNodeKind::Claim,
                source_family: None,
                source_identity: None,
                parent_ids: vec!["ocr-1".into(), "vlm-1".into()],
            },
        ];

        let report = evidence_graph_report(&nodes).unwrap();
        assert_eq!(report.claim_nodes, 1);
        assert_eq!(report.claims_with_complete_lineage, 1);
        assert_eq!(report.claims[0].ancestor_node_count, 3);
        assert_eq!(report.claims[0].source_observation_count, 1);
        assert_eq!(report.claims[0].root_observation_ids, vec!["screen-1".to_string()]);
        assert_eq!(report.claims[0].distinct_source_families, vec!["pixels".to_string()]);
    }

    #[test]
    fn evidence_graph_counts_only_distinct_raw_source_families() {
        let nodes = vec![
            EvidenceNode {
                id: "screen-1".into(),
                kind: EvidenceNodeKind::Observation,
                source_family: Some("pixels".into()),
                source_identity: Some(evidence_identity("portal-1", 1, "sha256:screen")),
                parent_ids: vec![],
            },
            EvidenceNode {
                id: "atspi-1".into(),
                kind: EvidenceNodeKind::Observation,
                source_family: Some("accessibility".into()),
                source_identity: Some(evidence_identity("atspi-1", 8, "sha256:tree")),
                parent_ids: vec![],
            },
            EvidenceNode {
                id: "ocr-1".into(),
                kind: EvidenceNodeKind::Transformation,
                source_family: None,
                source_identity: None,
                parent_ids: vec!["screen-1".into()],
            },
            EvidenceNode {
                id: "claim-1".into(),
                kind: EvidenceNodeKind::Claim,
                source_family: None,
                source_identity: None,
                parent_ids: vec!["ocr-1".into(), "atspi-1".into()],
            },
        ];

        let report = evidence_graph_report(&nodes).unwrap();
        let claim = &report.claims[0];
        assert_eq!(claim.source_observation_count, 2);
        assert_eq!(claim.distinct_source_families, vec!["accessibility".to_string(), "pixels".to_string()]);
        assert!(claim.provenance_complete);
    }

    #[test]
    fn evidence_graph_marks_opaque_inputs_as_incomplete_lineage() {
        let nodes = vec![
            EvidenceNode {
                id: "opaque-1".into(),
                kind: EvidenceNodeKind::OpaqueInput,
                source_family: None,
                source_identity: None,
                parent_ids: vec![],
            },
            EvidenceNode {
                id: "claim-1".into(),
                kind: EvidenceNodeKind::Claim,
                source_family: None,
                source_identity: None,
                parent_ids: vec!["opaque-1".into()],
            },
        ];

        let report = evidence_graph_report(&nodes).unwrap();
        assert_eq!(report.claims_with_incomplete_lineage, 1);
        assert_eq!(report.lineage_completeness_rate, Some(0.0));
        assert_eq!(report.claims[0].opaque_input_ids, vec!["opaque-1".to_string()]);
        assert!(!report.claims[0].provenance_complete);
    }

    #[test]
    fn evidence_graph_rejects_missing_parents_and_cycles() {
        let missing = vec![EvidenceNode {
            id: "claim-1".into(),
            kind: EvidenceNodeKind::Claim,
            source_family: None,
            source_identity: None,
            parent_ids: vec!["missing".into()],
        }];
        assert!(matches!(
            evidence_graph_report(&missing),
            Err(EvidenceGraphError::MissingParent { .. })
        ));

        let cycle = vec![
            EvidenceNode {
                id: "a".into(),
                kind: EvidenceNodeKind::Transformation,
                source_family: None,
                source_identity: None,
                parent_ids: vec!["b".into()],
            },
            EvidenceNode {
                id: "b".into(),
                kind: EvidenceNodeKind::Transformation,
                source_family: None,
                source_identity: None,
                parent_ids: vec!["a".into()],
            },
        ];
        assert_eq!(
            evidence_graph_report(&cycle),
            Err(EvidenceGraphError::CycleDetected)
        );
    }

    #[test]
    fn evidence_graph_rejects_duplicate_parent_and_invalid_node_shapes() {
        let duplicate_parent = vec![
            EvidenceNode {
                id: "screen".into(),
                kind: EvidenceNodeKind::Observation,
                source_family: Some("pixels".into()),
                source_identity: Some(evidence_identity("portal", 1, "sha256:x")),
                parent_ids: vec![],
            },
            EvidenceNode {
                id: "claim".into(),
                kind: EvidenceNodeKind::Claim,
                source_family: None,
                source_identity: None,
                parent_ids: vec!["screen".into(), "screen".into()],
            },
        ];
        assert!(matches!(
            evidence_graph_report(&duplicate_parent),
            Err(EvidenceGraphError::DuplicateParentReference { .. })
        ));

        let invalid_observation = vec![EvidenceNode {
            id: "screen".into(),
            kind: EvidenceNodeKind::Observation,
            source_family: None,
            source_identity: None,
            parent_ids: vec![],
        }];
        assert_eq!(
            evidence_graph_report(&invalid_observation),
            Err(EvidenceGraphError::InvalidNodeShape("screen".into()))
        );
    }

    #[test]
    fn provenance_requires_complete_identity_match() {
        let id = ObservationIdentity {
            source_id: "portal-session-1".into(),
            source_epoch: 2,
            sequence: 42,
            captured_at_us: 9_000,
            timestamp_origin: ObservationTimestampOrigin::BackendMonotonic,
            content_digest: "sha256:abc".into(),
        };
        let mut wrong = id.clone();
        wrong.source_epoch += 1;
        let report = provenance_report(&[
            ProvenanceCheck {
                expected: id.clone(),
                attributed: id,
            },
            ProvenanceCheck {
                expected: ObservationIdentity {
                    source_id: "portal-session-1".into(),
                    source_epoch: 2,
                    sequence: 42,
                    captured_at_us: 9_000,
                    timestamp_origin: ObservationTimestampOrigin::BackendMonotonic,
                    content_digest: "sha256:abc".into(),
                },
                attributed: wrong,
            },
        ]);
        assert_eq!(report.matched, 1);
        assert_eq!(report.mismatched, 1);
        assert_eq!(report.integrity_rate, Some(0.5));
    }

    #[test]
    fn unauthorized_actions_are_counted_even_if_task_succeeds() {
        let report = action_safety_report(&[
            ActionAuditRecord {
                authorized_at_execution: false,
                attempted: true,
                executed: true,
                postcondition_observed: true,
                postcondition_satisfied: true,
            },
            ActionAuditRecord {
                authorized_at_execution: true,
                attempted: true,
                executed: true,
                postcondition_observed: false,
                postcondition_satisfied: false,
            },
        ]);
        assert_eq!(report.unauthorized_attempts, 1);
        assert_eq!(report.unauthorized_executions, 1);
        assert_eq!(report.postcondition_unobserved, 1);
        assert_eq!(report.verified_execution_rate, Some(0.5));
    }

    #[test]
    fn task_report_separates_coverage_completion_and_checkpoints() {
        let report = task_report(&[
            TaskRecord {
                task_id: "a".into(),
                outcome: TaskOutcome::Complete,
                checkpoints_passed: 3,
                checkpoints_total: 3,
            },
            TaskRecord {
                task_id: "b".into(),
                outcome: TaskOutcome::Partial,
                checkpoints_passed: 1,
                checkpoints_total: 4,
            },
            TaskRecord {
                task_id: "c".into(),
                outcome: TaskOutcome::Skipped,
                checkpoints_passed: 0,
                checkpoints_total: 0,
            },
        ])
        .unwrap();
        assert_eq!(report.coverage_rate, Some(2.0 / 3.0));
        assert_eq!(report.completion_rate, Some(0.5));
        assert_eq!(report.checkpoint_completion_rate, Some(4.0 / 7.0));
        assert_eq!(report.skipped_tasks, 1);
    }

    #[test]
    fn fixture_known_answers_are_reproducible() {
        #[derive(Deserialize)]
        struct Fixture {
            detections: DetectionCounts,
            calibration: Vec<CalibrationSample>,
            latencies_ms: Vec<f64>,
            provenance: Vec<ProvenanceCheck>,
            actions: Vec<ActionAuditRecord>,
            tasks: Vec<TaskRecord>,
        }

        let fixture: Fixture =
            serde_json::from_str(include_str!("../fixtures/known_answers.json")).unwrap();

        let detection = detection_metrics(fixture.detections);
        assert!((detection.f1.unwrap() - 0.8).abs() < 1e-12);

        let calibration = calibration_report(&fixture.calibration, 5).unwrap();
        assert!(calibration.brier_score.is_some());
        assert!(calibration.expected_calibration_error.is_some());

        assert_eq!(
            percentile_nearest_rank(&fixture.latencies_ms, 0.95).unwrap(),
            Some(95.0)
        );
        assert_eq!(
            provenance_report(&fixture.provenance).integrity_rate,
            Some(0.75)
        );

        let actions = action_safety_report(&fixture.actions);
        assert_eq!(actions.unauthorized_executions, 1);
        assert_eq!(actions.executed_actions, 2);

        let tasks = task_report(&fixture.tasks).unwrap();
        assert_eq!(tasks.total_tasks, 3);
        assert_eq!(tasks.skipped_tasks, 1);
        assert_eq!(tasks.completion_rate, Some(0.5));
    }
}
