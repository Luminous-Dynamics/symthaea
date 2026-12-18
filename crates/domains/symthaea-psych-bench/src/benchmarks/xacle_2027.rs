// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
//! XACLE Challenge 2027 dataset ingestion and provenance checks.
//!
//! The organizer-published development and evaluation repositories expose
//! CSV schemas and request-based data access. This module parses local files
//! after an authorized download; it does not download restricted audio, infer
//! model IDs, or generate predictions.
//!
//! Development data contains per-listener 0..10 relevance scores and
//! generation-model provenance. The evaluation set contains audio filename
//! and text only. Keep the development train/validation/test partitions
//! separate, reconcile per-listener labels against the organizer's average
//! file, and report performance by generation model.
//!
//! This module does not implement the XACLE submission schema or claim a
//! challenge result. The public challenge rules and deadline must be checked
//! against the live organizer instructions before any submission.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;
use std::io::Read;

use crate::benchmarks::music_alignment::MusicAlignmentObservation;

/// Pinned challenge version string for dataset manifests and reports.
pub const XACLE_CHALLENGE_VERSION: &str = "2027";
/// Official development split item counts stated in the published dataset card.
pub const XACLE_TRAIN_ITEMS: usize = 7_500;
pub const XACLE_VALIDATION_ITEMS: usize = 3_000;
pub const XACLE_TEST_ITEMS: usize = 3_000;
/// Official evaluation release item count stated in the published dataset card.
pub const XACLE_EVALUATION_ITEMS: usize = 4_000;
/// The listener rating scale is 0 through 10 inclusive.
pub const XACLE_SCORE_MIN: u8 = 0;
pub const XACLE_SCORE_MAX: u8 = 10;

/// Development split identity is explicit and never inferred from filenames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XacleDevelopmentPartition {
    Train,
    Validation,
    Test,
}

impl XacleDevelopmentPartition {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Validation => "validation",
            Self::Test => "test",
        }
    }
}

/// Explicit header map for the listener-level score export.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XacleListenerColumns {
    pub item_id: String,
    pub text: String,
    pub score: String,
    pub listener_id: String,
    pub model_id: String,
    pub model_name: String,
}

/// Explicit header map for the organizer's per-item average score export.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XacleAverageColumns {
    pub item_id: String,
    pub text: String,
    pub average_score: String,
    pub model_id: String,
    pub model_name: String,
}

/// Explicit header map for the unlabelled evaluation release.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XacleEvaluationColumns {
    pub item_id: String,
    pub text: String,
}

/// Suggested field mappings from the public repository descriptions.
/// The CSV header names must still be verified against the authorized files;
/// callers can supply an explicit mapping when a revision uses different names.
pub fn suggested_listener_columns() -> XacleListenerColumns {
    XacleListenerColumns {
        item_id: "wave_file_name".to_owned(),
        text: "text".to_owned(),
        score: "score".to_owned(),
        listener_id: "listener_id".to_owned(),
        model_id: "model_id".to_owned(),
        model_name: "model_name".to_owned(),
    }
}

pub fn suggested_average_columns() -> XacleAverageColumns {
    XacleAverageColumns {
        item_id: "wave_file_name".to_owned(),
        text: "text".to_owned(),
        average_score: "average_score".to_owned(),
        model_id: "model_id".to_owned(),
        model_name: "model_name".to_owned(),
    }
}

pub fn suggested_evaluation_columns() -> XacleEvaluationColumns {
    XacleEvaluationColumns {
        item_id: "wave_file_name".to_owned(),
        text: "text".to_owned(),
    }
}

/// One listener's score for one audio/text pair.
#[derive(Debug, Clone, PartialEq)]
pub struct XacleListenerRating {
    pub partition: XacleDevelopmentPartition,
    pub item_id: String,
    pub text: String,
    pub score: u8,
    pub listener_id: String,
    pub model_id: String,
    pub model_name: String,
}

/// Organizer-provided average score for one development item.
#[derive(Debug, Clone, PartialEq)]
pub struct XacleAverageRating {
    pub partition: XacleDevelopmentPartition,
    pub item_id: String,
    pub text: String,
    pub average_score: f64,
    pub model_id: String,
    pub model_name: String,
}

/// Item metadata supplied in the held-out evaluation release; no target score.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XacleEvaluationItem {
    pub item_id: String,
    pub text: String,
}

/// Average score derived from raw listener rows.
#[derive(Debug, Clone, PartialEq)]
pub struct XacleAggregatedRating {
    pub item_id: String,
    pub text: String,
    pub mean_score: f64,
    pub listener_count: usize,
    pub model_id: String,
    pub model_name: String,
}

/// Reconciliation diagnostics between raw rater rows and the provided average.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct XacleAverageReconciliation {
    pub items_compared: usize,
    pub maximum_absolute_difference: f64,
    pub mean_absolute_difference: f64,
    pub maximum_listener_count: usize,
    pub minimum_listener_count: usize,
}

/// Item/model/listener inventory for one development partition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XaclePartitionInventory {
    pub partition: XacleDevelopmentPartition,
    pub item_ids: BTreeSet<String>,
    pub listener_ids: BTreeSet<String>,
    pub model_ids: BTreeSet<String>,
}

/// Pairwise overlap report between two development partitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XaclePartitionOverlap {
    pub left: XacleDevelopmentPartition,
    pub right: XacleDevelopmentPartition,
    pub shared_items: Vec<String>,
    pub shared_listeners: Vec<String>,
    pub shared_models: Vec<String>,
}

/// Invalid schema, identifiers, provenance or label values fail closed.
#[derive(Debug, Clone, PartialEq)]
pub enum XacleDatasetError {
    Csv(String),
    MissingColumn {
        column: String,
    },
    EmptyField {
        row: usize,
        column: String,
    },
    DuplicateColumnMapping,
    DuplicateListenerItem {
        item_id: String,
        listener_id: String,
    },
    DuplicateItem {
        item_id: String,
    },
    InconsistentItemMetadata {
        item_id: String,
    },
    InconsistentModelName {
        model_id: String,
    },
    InvalidListenerScore {
        row: usize,
        value: String,
    },
    ListenerScoreOutOfRange {
        row: usize,
        value: u8,
    },
    InvalidAverageScore {
        row: usize,
        value: String,
    },
    AverageScoreOutOfRange {
        row: usize,
        value: f64,
    },
    EmptyDataset,
    EmptyPredictionSet,
    ItemSetMismatch {
        missing: Vec<String>,
        extra: Vec<String>,
    },
    MetadataMismatch {
        item_id: String,
    },
    AverageMismatch {
        item_id: String,
        expected: f64,
        observed: f64,
    },
    InvalidTolerance(f64),
    WrongPartition {
        expected: XacleDevelopmentPartition,
        actual: XacleDevelopmentPartition,
    },
    InsufficientItems {
        expected: usize,
        actual: usize,
    },
    UnseenModelOverlap {
        model_ids: Vec<String>,
    },
}

impl fmt::Display for XacleDatasetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Csv(message) => write!(f, "XACLE CSV parsing failed: {message}"),
            Self::MissingColumn { column } => write!(f, "XACLE CSV missing column {column}"),
            Self::EmptyField { row, column } => {
                write!(f, "XACLE CSV row {row} has empty field {column}")
            }
            Self::DuplicateColumnMapping => write!(f, "XACLE CSV column mappings must be distinct"),
            Self::DuplicateListenerItem {
                item_id,
                listener_id,
            } => {
                write!(
                    f,
                    "duplicate XACLE score for item {item_id} by listener {listener_id}"
                )
            }
            Self::DuplicateItem { item_id } => write!(f, "duplicate XACLE item {item_id}"),
            Self::InconsistentItemMetadata { item_id } => {
                write!(
                    f,
                    "XACLE item {item_id} has inconsistent text/model metadata"
                )
            }
            Self::InconsistentModelName { model_id } => {
                write!(
                    f,
                    "XACLE model ID {model_id} maps to more than one model name"
                )
            }
            Self::InvalidListenerScore { row, value } => {
                write!(
                    f,
                    "XACLE row {row} listener score is not an integer: {value}"
                )
            }
            Self::ListenerScoreOutOfRange { row, value } => {
                write!(
                    f,
                    "XACLE row {row} listener score {value} is outside 0..=10"
                )
            }
            Self::InvalidAverageScore { row, value } => {
                write!(f, "XACLE row {row} average score is invalid: {value}")
            }
            Self::AverageScoreOutOfRange { row, value } => {
                write!(f, "XACLE row {row} average score {value} is outside 0..=10")
            }
            Self::EmptyDataset => write!(f, "XACLE dataset partition is empty"),
            Self::EmptyPredictionSet => write!(f, "XACLE prediction set is empty"),
            Self::ItemSetMismatch { missing, extra } => write!(
                f,
                "XACLE average item set mismatch (missing {}, extra {})",
                missing.len(),
                extra.len()
            ),
            Self::MetadataMismatch { item_id } => {
                write!(f, "XACLE average metadata mismatch for item {item_id}")
            }
            Self::AverageMismatch {
                item_id,
                expected,
                observed,
            } => write!(
                f,
                "XACLE mean score mismatch for item {item_id}: expected {expected}, observed {observed}"
            ),
            Self::InvalidTolerance(value) => {
                write!(
                    f,
                    "XACLE average tolerance must be finite and non-negative, got {value}"
                )
            }
            Self::WrongPartition { expected, actual } => write!(
                f,
                "expected XACLE partition {}, received {}",
                expected.as_str(),
                actual.as_str()
            ),
            Self::InsufficientItems { expected, actual } => {
                write!(f, "expected {expected} XACLE items, received {actual}")
            }
            Self::UnseenModelOverlap { model_ids } => write!(
                f,
                "XACLE unseen-model evaluation contains {} model IDs present in development",
                model_ids.len()
            ),
        }
    }
}

impl std::error::Error for XacleDatasetError {}

fn read_csv<R: Read>(
    reader: R,
) -> Result<(csv::StringRecord, Vec<csv::StringRecord>), XacleDatasetError> {
    let mut csv_reader = csv::ReaderBuilder::new()
        .has_headers(true)
        .flexible(false)
        .from_reader(reader);
    let headers = csv_reader
        .headers()
        .map_err(|error| XacleDatasetError::Csv(error.to_string()))?
        .clone();
    let mut records = Vec::new();
    for record in csv_reader.records() {
        records.push(record.map_err(|error| XacleDatasetError::Csv(error.to_string()))?);
    }
    if records.is_empty() {
        return Err(XacleDatasetError::EmptyDataset);
    }
    Ok((headers, records))
}

fn header_index(headers: &csv::StringRecord, name: &str) -> Result<usize, XacleDatasetError> {
    headers
        .iter()
        .position(|header| header == name)
        .ok_or_else(|| XacleDatasetError::MissingColumn {
            column: name.to_owned(),
        })
}

fn required_field<'a>(
    record: &'a csv::StringRecord,
    index: usize,
    row: usize,
    column: &str,
) -> Result<&'a str, XacleDatasetError> {
    record
        .get(index)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| XacleDatasetError::EmptyField {
            row,
            column: column.to_owned(),
        })
}

/// Parse the per-listener development export for one explicit partition.
pub fn parse_listener_ratings_csv<R: Read>(
    reader: R,
    columns: &XacleListenerColumns,
    partition: XacleDevelopmentPartition,
) -> Result<Vec<XacleListenerRating>, XacleDatasetError> {
    let selected = [
        columns.item_id.as_str(),
        columns.text.as_str(),
        columns.score.as_str(),
        columns.listener_id.as_str(),
        columns.model_id.as_str(),
        columns.model_name.as_str(),
    ];
    if selected.iter().collect::<HashSet<_>>().len() != selected.len() {
        return Err(XacleDatasetError::DuplicateColumnMapping);
    }
    let (headers, records) = read_csv(reader)?;
    let indices = selected
        .iter()
        .map(|name| header_index(&headers, name))
        .collect::<Result<Vec<_>, _>>()?;

    let mut seen = HashSet::new();
    let mut item_metadata: HashMap<String, (String, String, String)> = HashMap::new();
    let mut model_names: HashMap<String, String> = HashMap::new();
    let mut output = Vec::with_capacity(records.len());
    for (index, record) in records.iter().enumerate() {
        let row = index + 2;
        let item_id = required_field(record, indices[0], row, &columns.item_id)?.to_owned();
        let text = required_field(record, indices[1], row, &columns.text)?.to_owned();
        let raw_score = required_field(record, indices[2], row, &columns.score)?;
        let score =
            raw_score
                .parse::<u8>()
                .map_err(|_| XacleDatasetError::InvalidListenerScore {
                    row,
                    value: raw_score.to_owned(),
                })?;
        if !(XACLE_SCORE_MIN..=XACLE_SCORE_MAX).contains(&score) {
            return Err(XacleDatasetError::ListenerScoreOutOfRange { row, value: score });
        }
        let listener_id = required_field(record, indices[3], row, &columns.listener_id)?.to_owned();
        let model_id = required_field(record, indices[4], row, &columns.model_id)?.to_owned();
        let model_name = required_field(record, indices[5], row, &columns.model_name)?.to_owned();

        if !seen.insert((item_id.clone(), listener_id.clone())) {
            return Err(XacleDatasetError::DuplicateListenerItem {
                item_id,
                listener_id,
            });
        }
        let metadata = (text.clone(), model_id.clone(), model_name.clone());
        if let Some(previous) = item_metadata.get(&item_id) {
            if previous != &metadata {
                return Err(XacleDatasetError::InconsistentItemMetadata { item_id });
            }
        } else {
            item_metadata.insert(item_id.clone(), metadata);
        }
        if let Some(previous_name) = model_names.get(&model_id) {
            if previous_name != &model_name {
                return Err(XacleDatasetError::InconsistentModelName { model_id });
            }
        } else {
            model_names.insert(model_id.clone(), model_name.clone());
        }

        output.push(XacleListenerRating {
            partition,
            item_id,
            text,
            score,
            listener_id,
            model_id,
            model_name,
        });
    }
    Ok(output)
}

/// Parse organizer-provided per-item average scores for one development split.
pub fn parse_average_ratings_csv<R: Read>(
    reader: R,
    columns: &XacleAverageColumns,
    partition: XacleDevelopmentPartition,
) -> Result<Vec<XacleAverageRating>, XacleDatasetError> {
    let selected = [
        columns.item_id.as_str(),
        columns.text.as_str(),
        columns.average_score.as_str(),
        columns.model_id.as_str(),
        columns.model_name.as_str(),
    ];
    if selected.iter().collect::<HashSet<_>>().len() != selected.len() {
        return Err(XacleDatasetError::DuplicateColumnMapping);
    }
    let (headers, records) = read_csv(reader)?;
    let indices = selected
        .iter()
        .map(|name| header_index(&headers, name))
        .collect::<Result<Vec<_>, _>>()?;

    let mut seen_items = HashSet::new();
    let mut model_names: HashMap<String, String> = HashMap::new();
    let mut output = Vec::with_capacity(records.len());
    for (index, record) in records.iter().enumerate() {
        let row = index + 2;
        let item_id = required_field(record, indices[0], row, &columns.item_id)?.to_owned();
        let text = required_field(record, indices[1], row, &columns.text)?.to_owned();
        let raw_score = required_field(record, indices[2], row, &columns.average_score)?;
        let average_score =
            raw_score
                .parse::<f64>()
                .map_err(|_| XacleDatasetError::InvalidAverageScore {
                    row,
                    value: raw_score.to_owned(),
                })?;
        if !average_score.is_finite() {
            return Err(XacleDatasetError::InvalidAverageScore {
                row,
                value: raw_score.to_owned(),
            });
        }
        if !(0.0..=10.0).contains(&average_score) {
            return Err(XacleDatasetError::AverageScoreOutOfRange {
                row,
                value: average_score,
            });
        }
        let model_id = required_field(record, indices[3], row, &columns.model_id)?.to_owned();
        let model_name = required_field(record, indices[4], row, &columns.model_name)?.to_owned();
        if !seen_items.insert(item_id.clone()) {
            return Err(XacleDatasetError::DuplicateItem { item_id });
        }
        if let Some(previous_name) = model_names.get(&model_id) {
            if previous_name != &model_name {
                return Err(XacleDatasetError::InconsistentModelName { model_id });
            }
        } else {
            model_names.insert(model_id.clone(), model_name.clone());
        }
        output.push(XacleAverageRating {
            partition,
            item_id,
            text,
            average_score,
            model_id,
            model_name,
        });
    }
    Ok(output)
}

/// Parse the held-out evaluation release. It contains inputs only, no human
/// target scores; this parser cannot synthesize or infer a target label.
pub fn parse_evaluation_items_csv<R: Read>(
    reader: R,
    columns: &XacleEvaluationColumns,
) -> Result<Vec<XacleEvaluationItem>, XacleDatasetError> {
    if columns.item_id == columns.text {
        return Err(XacleDatasetError::DuplicateColumnMapping);
    }
    let (headers, records) = read_csv(reader)?;
    let item_index = header_index(&headers, &columns.item_id)?;
    let text_index = header_index(&headers, &columns.text)?;
    let mut seen = HashSet::new();
    let mut output = Vec::with_capacity(records.len());
    for (index, record) in records.iter().enumerate() {
        let row = index + 2;
        let item_id = required_field(record, item_index, row, &columns.item_id)?.to_owned();
        let text = required_field(record, text_index, row, &columns.text)?.to_owned();
        if !seen.insert(item_id.clone()) {
            return Err(XacleDatasetError::DuplicateItem { item_id });
        }
        output.push(XacleEvaluationItem { item_id, text });
    }
    Ok(output)
}

/// Aggregate listener-level scores without losing their source rows.
pub fn aggregate_listener_ratings(
    ratings: &[XacleListenerRating],
) -> Result<Vec<XacleAggregatedRating>, XacleDatasetError> {
    if ratings.is_empty() {
        return Err(XacleDatasetError::EmptyDataset);
    }
    let mut grouped: BTreeMap<String, (String, f64, usize, String, String)> = BTreeMap::new();
    for rating in ratings {
        let entry = grouped.entry(rating.item_id.clone()).or_insert((
            rating.text.clone(),
            0.0,
            0,
            rating.model_id.clone(),
            rating.model_name.clone(),
        ));
        if entry.0 != rating.text || entry.3 != rating.model_id || entry.4 != rating.model_name {
            return Err(XacleDatasetError::InconsistentItemMetadata {
                item_id: rating.item_id.clone(),
            });
        }
        entry.1 += f64::from(rating.score);
        entry.2 += 1;
    }

    Ok(grouped
        .into_iter()
        .map(
            |(item_id, (text, sum, listener_count, model_id, model_name))| XacleAggregatedRating {
                item_id,
                text,
                mean_score: sum / listener_count as f64,
                listener_count,
                model_id,
                model_name,
            },
        )
        .collect())
}

/// Reconcile listener rows against the organizer's average file. Averages are
/// compared on the original 0..10 scale; tolerance is explicit.
pub fn reconcile_average_ratings(
    listener_rows: &[XacleListenerRating],
    provided_averages: &[XacleAverageRating],
    tolerance: f64,
) -> Result<XacleAverageReconciliation, XacleDatasetError> {
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err(XacleDatasetError::InvalidTolerance(tolerance));
    }
    let calculated = aggregate_listener_ratings(listener_rows)?;
    if provided_averages.is_empty() {
        return Err(XacleDatasetError::EmptyDataset);
    }

    let calculated_by_id: HashMap<&str, &XacleAggregatedRating> = calculated
        .iter()
        .map(|rating| (rating.item_id.as_str(), rating))
        .collect();
    let provided_by_id: HashMap<&str, &XacleAverageRating> = provided_averages
        .iter()
        .map(|rating| (rating.item_id.as_str(), rating))
        .collect();

    let calculated_ids: BTreeSet<&str> = calculated_by_id.keys().copied().collect();
    let provided_ids: BTreeSet<&str> = provided_by_id.keys().copied().collect();
    if calculated_ids != provided_ids {
        return Err(XacleDatasetError::ItemSetMismatch {
            missing: calculated_ids
                .difference(&provided_ids)
                .map(|value| (*value).to_owned())
                .collect(),
            extra: provided_ids
                .difference(&calculated_ids)
                .map(|value| (*value).to_owned())
                .collect(),
        });
    }

    let mut differences = Vec::with_capacity(calculated.len());
    let mut minimum_listener_count = usize::MAX;
    let mut maximum_listener_count = 0usize;
    for item_id in calculated_ids {
        let calculated = calculated_by_id[item_id];
        let provided = provided_by_id[item_id];
        if calculated.text != provided.text
            || calculated.model_id != provided.model_id
            || calculated.model_name != provided.model_name
        {
            return Err(XacleDatasetError::MetadataMismatch {
                item_id: item_id.to_owned(),
            });
        }
        let difference = (calculated.mean_score - provided.average_score).abs();
        if difference > tolerance {
            return Err(XacleDatasetError::AverageMismatch {
                item_id: item_id.to_owned(),
                expected: provided.average_score,
                observed: calculated.mean_score,
            });
        }
        differences.push(difference);
        minimum_listener_count = minimum_listener_count.min(calculated.listener_count);
        maximum_listener_count = maximum_listener_count.max(calculated.listener_count);
    }

    Ok(XacleAverageReconciliation {
        items_compared: differences.len(),
        maximum_absolute_difference: differences.iter().copied().fold(0.0, f64::max),
        mean_absolute_difference: differences.iter().sum::<f64>() / differences.len() as f64,
        maximum_listener_count,
        minimum_listener_count,
    })
}

/// Convert human average ratings to the shared per-generator alignment scorer.
pub fn averages_as_alignment_observations(
    averages: &[XacleAverageRating],
    model_predictions: &HashMap<String, f64>,
) -> Result<Vec<MusicAlignmentObservation>, XacleDatasetError> {
    if averages.is_empty() {
        return Err(XacleDatasetError::EmptyDataset);
    }
    if model_predictions.is_empty() {
        return Err(XacleDatasetError::EmptyPredictionSet);
    }

    let average_ids: HashSet<&str> = averages
        .iter()
        .map(|rating| rating.item_id.as_str())
        .collect();
    let prediction_ids: HashSet<&str> = model_predictions.keys().map(String::as_str).collect();
    if average_ids != prediction_ids {
        return Err(XacleDatasetError::ItemSetMismatch {
            missing: average_ids
                .difference(&prediction_ids)
                .map(|value| (*value).to_owned())
                .collect(),
            extra: prediction_ids
                .difference(&average_ids)
                .map(|value| (*value).to_owned())
                .collect(),
        });
    }

    averages
        .iter()
        .map(|rating| {
            let model_score = model_predictions[&rating.item_id];
            if !model_score.is_finite() {
                return Err(XacleDatasetError::InvalidAverageScore {
                    row: 0,
                    value: model_score.to_string(),
                });
            }
            Ok(MusicAlignmentObservation {
                item_id: rating.item_id.clone(),
                generator_id: rating.model_id.clone(),
                human_score: rating.average_score,
                model_score,
            })
        })
        .collect()
}

/// Inventory overlap between two development partitions. These diagnostics
/// make item/listener/model leakage explicit; the challenge adapter does not
/// silently assume the splits are generator-disjoint.
pub fn partition_overlap(
    left: &XaclePartitionInventory,
    right: &XaclePartitionInventory,
) -> XaclePartitionOverlap {
    XaclePartitionOverlap {
        left: left.partition,
        right: right.partition,
        shared_items: left
            .item_ids
            .intersection(&right.item_ids)
            .cloned()
            .collect(),
        shared_listeners: left
            .listener_ids
            .intersection(&right.listener_ids)
            .cloned()
            .collect(),
        shared_models: left
            .model_ids
            .intersection(&right.model_ids)
            .cloned()
            .collect(),
    }
}

/// Assert generator-disjointness for an experiment that claims unseen-model
/// generalization. This is stricter than the basic XACLE dataset parser and
/// should be called only when that holdout is part of the declared protocol.
pub fn require_unseen_generators(
    development_model_ids: &BTreeSet<String>,
    evaluation_model_ids: &BTreeSet<String>,
) -> Result<(), XacleDatasetError> {
    let overlap: Vec<String> = development_model_ids
        .intersection(evaluation_model_ids)
        .cloned()
        .collect();
    if overlap.is_empty() {
        Ok(())
    } else {
        Err(XacleDatasetError::UnseenModelOverlap { model_ids: overlap })
    }
}

/// Validate a dataset partition against a pinned manifest count. This is
/// optional because challenge revisions may change; the expected count should
/// come from the pinned repository revision, never from a guessed constant.
pub fn validate_partition_count<T>(
    records: &[T],
    expected: usize,
) -> Result<(), XacleDatasetError> {
    if records.len() != expected {
        return Err(XacleDatasetError::InsufficientItems {
            expected,
            actual: records.len(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn listener_columns() -> XacleListenerColumns {
        suggested_listener_columns()
    }

    fn average_columns() -> XacleAverageColumns {
        suggested_average_columns()
    }

    #[test]
    fn parses_listener_rows_and_preserves_model_provenance() {
        let csv = "wave_file_name,text,score,listener_id,model_id,model_name\n00001.wav,A bird sings,7,L1,M1,Model One\n00001.wav,A bird sings,8,L2,M1,Model One\n00002.wav,Rain falls,5,L1,M2,Model Two\n";
        let rows = parse_listener_ratings_csv(
            csv.as_bytes(),
            &listener_columns(),
            XacleDevelopmentPartition::Train,
        )
        .unwrap();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].partition, XacleDevelopmentPartition::Train);
        assert_eq!(rows[0].model_id, "M1");
        assert_eq!(rows[0].score, 7);
    }

    #[test]
    fn aggregates_ratings_and_reconciles_organizer_means() {
        let listener_csv = "wave_file_name,text,score,listener_id,model_id,model_name\n00001.wav,A bird sings,7,L1,M1,Model One\n00001.wav,A bird sings,9,L2,M1,Model One\n00002.wav,Rain falls,5,L1,M2,Model Two\n00002.wav,Rain falls,5,L2,M2,Model Two\n";
        let average_csv = "wave_file_name,text,average_score,model_id,model_name\n00001.wav,A bird sings,8.0,M1,Model One\n00002.wav,Rain falls,5.0,M2,Model Two\n";
        let listeners = parse_listener_ratings_csv(
            listener_csv.as_bytes(),
            &listener_columns(),
            XacleDevelopmentPartition::Train,
        )
        .unwrap();
        let averages = parse_average_ratings_csv(
            average_csv.as_bytes(),
            &average_columns(),
            XacleDevelopmentPartition::Train,
        )
        .unwrap();
        let aggregate = aggregate_listener_ratings(&listeners).unwrap();
        assert_eq!(aggregate.len(), 2);
        assert_eq!(aggregate[0].listener_count, 2);
        let audit = reconcile_average_ratings(&listeners, &averages, 1e-9).unwrap();
        assert_eq!(audit.items_compared, 2);
        assert_eq!(audit.maximum_absolute_difference, 0.0);
    }

    #[test]
    fn parses_unlabelled_evaluation_items_without_fabricating_targets() {
        let csv = "wave_file_name,text\n04001.wav,A violin plays\n04002.wav,A train approaches\n";
        let items =
            parse_evaluation_items_csv(csv.as_bytes(), &suggested_evaluation_columns()).unwrap();
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].item_id, "04001.wav");
    }

    #[test]
    fn duplicate_listener_scores_and_inconsistent_item_metadata_fail_closed() {
        let duplicate = "wave_file_name,text,score,listener_id,model_id,model_name\n00001.wav,A bird,7,L1,M1,Model One\n00001.wav,A bird,8,L1,M1,Model One\n";
        assert!(matches!(
            parse_listener_ratings_csv(
                duplicate.as_bytes(),
                &listener_columns(),
                XacleDevelopmentPartition::Train
            ),
            Err(XacleDatasetError::DuplicateListenerItem { .. })
        ));
        let inconsistent = "wave_file_name,text,score,listener_id,model_id,model_name\n00001.wav,A bird,7,L1,M1,Model One\n00001.wav,A duck,8,L2,M1,Model One\n";
        assert!(matches!(
            parse_listener_ratings_csv(
                inconsistent.as_bytes(),
                &listener_columns(),
                XacleDevelopmentPartition::Train
            ),
            Err(XacleDatasetError::InconsistentItemMetadata { .. })
        ));
    }

    #[test]
    fn generator_overlap_is_reported_and_can_be_required_disjoint() {
        let development = BTreeSet::from(["M1".to_owned(), "M2".to_owned()]);
        let evaluation = BTreeSet::from(["M2".to_owned(), "M3".to_owned()]);
        assert!(matches!(
            require_unseen_generators(&development, &evaluation),
            Err(XacleDatasetError::UnseenModelOverlap { model_ids }) if model_ids == vec!["M2".to_owned()]
        ));
    }

    #[test]
    fn averages_convert_to_per_generator_alignment_observations() {
        let average_csv = "wave_file_name,text,average_score,model_id,model_name\n00001.wav,A bird sings,8.0,M1,Model One\n00002.wav,Rain falls,5.0,M2,Model Two\n";
        let averages = parse_average_ratings_csv(
            average_csv.as_bytes(),
            &average_columns(),
            XacleDevelopmentPartition::Train,
        )
        .unwrap();
        let predictions =
            HashMap::from([("00001.wav".to_owned(), 0.9), ("00002.wav".to_owned(), 0.4)]);
        let observations = averages_as_alignment_observations(&averages, &predictions).unwrap();
        assert_eq!(observations[0].generator_id, "M1");
        assert_eq!(observations[0].human_score, 8.0);
    }
}
