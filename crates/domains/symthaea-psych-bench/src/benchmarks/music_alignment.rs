// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
//! Continuous human-relevance scoring for music/text-audio alignment.
//!
//! Provides Spearman rho, tie-aware Kendall tau-b, Pearson r, MAE, and RMSE,
//! with per-generation-system breakdowns. This is a metric/scorer substrate,
//! not an XACLE dataset adapter or a model result. Generator IDs must come
//! from verified provenance metadata, not inferred from audio content.
//!
//! Group-wise metrics are reported separately so a high pooled correlation
//! cannot conceal failure on one synthesis family. This module does not claim
//! that correlation measures overall musical quality or listener preference.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt;
use std::io::Read;

/// One item with an independently obtained human relevance target and model
/// prediction. Scores may use any common numeric scale; correlation is scale
/// invariant, while MAE/RMSE remain in that declared scale.
#[derive(Debug, Clone, PartialEq)]
pub struct MusicAlignmentObservation {
    pub item_id: String,
    pub generator_id: String,
    pub human_score: f64,
    pub model_score: f64,
}

/// One individual listener's score for one item. The model prediction is
/// item-level and therefore must remain identical across raters for that item.
/// This preserves disagreement rather than replacing the human panel with an
/// averaged consensus target.
#[derive(Debug, Clone, PartialEq)]
pub struct MusicAlignmentRaterObservation {
    pub item_id: String,
    pub rater_id: String,
    pub generator_id: String,
    pub human_score: f64,
    pub model_score: f64,
}

/// Explicit long-form CSV column mapping for listener-level observations.
/// The score scales are not rescaled: MAE/RMSE remain in the declared source
/// scale and correlation metrics are scale invariant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MusicAlignmentCsvColumns {
    pub item_id: String,
    pub rater_id: String,
    pub generator_id: String,
    pub human_score: String,
    pub model_score: String,
}

/// XACLE 2027 development-reference row before model predictions are joined.
/// Generator IDs/names are provided in development metadata; they must not be
/// inferred for the blind evaluation set.
#[derive(Debug, Clone, PartialEq)]
pub struct Xacle2027DevelopmentReference {
    pub item_id: String,
    pub text: String,
    pub rater_id: String,
    pub generator_id: String,
    pub generator_name: String,
    /// Original individual listener score on the 0..=10 scale.
    pub human_score: f64,
}

/// Column binding for the XACLE 2027 development CSV. The public README fixes
/// metadata columns but does not publish the exact rating-header token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Xacle2027DevelopmentColumns {
    pub human_score_column: String,
}

impl Xacle2027DevelopmentColumns {
    pub fn new(human_score_column: impl Into<String>) -> Self {
        Self {
            human_score_column: human_score_column.into(),
        }
    }
}

/// One item-level model prediction to join to listener references.
#[derive(Debug, Clone, PartialEq)]
pub struct MusicItemPrediction {
    pub item_id: String,
    pub model_score: f64,
}

/// XACLE-specific item-mean target retaining the generator's published name.
#[derive(Debug, Clone, PartialEq)]
pub struct Xacle2027ConsensusTarget {
    pub item_id: String,
    pub generator_id: String,
    pub generator_name: String,
    pub mean_human_score: f64,
    pub model_score: f64,
    pub listener_count: usize,
}

/// Joined listener-level observations and separate per-item consensus targets.
#[derive(Debug, Clone, PartialEq)]
pub struct Xacle2027ScoredReference {
    pub listener_rows: Vec<MusicAlignmentRaterObservation>,
    pub consensus_targets: Vec<Xacle2027ConsensusTarget>,
}

/// Blind evaluation inputs expose item ID and text only, not human labels or
/// generation-system metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Xacle2027EvaluationItem {
    pub item_id: String,
    pub text: String,
}

/// Alignment report computed over individual listener×item observations.
#[derive(Debug, Clone, PartialEq)]
pub struct MusicAlignmentRaterReport {
    pub items: usize,
    pub raters: usize,
    pub ratings: usize,
    pub overall: MusicAlignmentMetrics,
    pub generator_macro: MusicAlignmentGeneratorMacro,
    pub per_generator: BTreeMap<String, MusicAlignmentMetrics>,
}

/// One item-level consensus target derived explicitly from individual listeners.
#[derive(Debug, Clone, PartialEq)]
pub struct MusicAlignmentConsensusTarget {
    pub item_id: String,
    pub generator_id: String,
    pub mean_human_score: f64,
    pub model_score: f64,
    pub listener_count: usize,
}

/// Official-style consensus evaluation, kept distinct from rater-row scoring.
#[derive(Debug, Clone, PartialEq)]
pub struct MusicAlignmentConsensusReport {
    pub items: usize,
    pub ratings: usize,
    pub mean_listeners_per_item: f64,
    pub targets: Vec<MusicAlignmentConsensusTarget>,
    pub alignment: MusicAlignmentReport,
}

/// Ranking and point-error metrics for one population or generator group.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MusicAlignmentMetrics {
    pub observations: usize,
    /// Rank-order agreement; higher is better.
    pub spearman_rho: f64,
    /// Tie-corrected rank association; higher is better.
    pub kendall_tau_b: f64,
    /// Linear association; higher is better.
    pub pearson_r: f64,
    /// Mean absolute error in the declared score scale; lower is better.
    pub mean_absolute_error: f64,
    /// Mean squared error in the declared score scale squared; lower is better.
    pub mean_squared_error: f64,
    /// Root mean squared error in the declared score scale; lower is better.
    pub root_mean_squared_error: f64,
}

/// Equal-weight averages across generation systems. These prevent a
/// high-volume generator from dominating the summary. They are descriptive
/// aggregates, not confidence intervals or a substitute for unseen-generator evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MusicAlignmentGeneratorMacro {
    pub generators: usize,
    pub mean_spearman_rho: f64,
    pub mean_kendall_tau_b: f64,
    pub mean_pearson_r: f64,
    pub mean_absolute_error: f64,
    pub mean_squared_error: f64,
    pub mean_root_mean_squared_error: f64,
    pub worst_generator_spearman_rho: f64,
}

/// Full alignment report, retaining per-generator performance.
#[derive(Debug, Clone, PartialEq)]
pub struct MusicAlignmentReport {
    pub overall: MusicAlignmentMetrics,
    pub generator_macro: MusicAlignmentGeneratorMacro,
    pub per_generator: BTreeMap<String, MusicAlignmentMetrics>,
}

/// Exact leave-one-generator-out evaluation fold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MusicAlignmentGeneratorFold {
    pub held_out_generator_id: String,
    pub train_indices: Vec<usize>,
    pub test_indices: Vec<usize>,
    pub train_generator_ids: Vec<String>,
    pub test_generator_ids: Vec<String>,
}

/// Invalid inputs fail closed rather than dropping observations.
#[derive(Debug, Clone, PartialEq)]
pub enum MusicAlignmentError {
    EmptyObservations,
    EmptyItemId {
        index: usize,
    },
    EmptyGeneratorId {
        index: usize,
    },
    EmptyRaterId {
        index: usize,
    },
    DuplicateItemId {
        item_id: String,
    },
    DuplicateRaterItem {
        item_id: String,
        rater_id: String,
    },
    InconsistentItemGenerator {
        item_id: String,
    },
    InconsistentItemPrediction {
        item_id: String,
    },
    InconsistentItemText {
        item_id: String,
    },
    InconsistentGeneratorName {
        item_id: String,
    },
    HumanScoreOutOfRange {
        item_id: String,
        value: f64,
    },
    HumanScoreNotInteger {
        item_id: String,
        value: f64,
    },
    DuplicatePrediction {
        item_id: String,
    },
    MissingPrediction {
        item_id: String,
    },
    UnexpectedPrediction {
        item_id: String,
    },
    NonFiniteHumanScore {
        item_id: String,
    },
    NonFiniteModelScore {
        item_id: String,
    },
    Csv(String),
    MissingCsvColumn {
        column: String,
    },
    EmptyCsvField {
        row: usize,
        column: String,
    },
    InvalidCsvNumber {
        row: usize,
        column: String,
        value: String,
    },
    TooFewObservations {
        group: String,
        count: usize,
    },
    TooFewGenerators {
        count: usize,
    },
    ZeroVarianceHuman {
        group: String,
    },
    ZeroVarianceModel {
        group: String,
    },
}

impl fmt::Display for MusicAlignmentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyObservations => {
                write!(f, "at least one music-alignment observation is required")
            }
            Self::EmptyItemId { index } => write!(f, "item ID at row {index} must not be empty"),
            Self::EmptyGeneratorId { index } => {
                write!(f, "generator ID at row {index} must not be empty")
            }
            Self::EmptyRaterId { index } => write!(f, "rater ID at row {index} must not be empty"),
            Self::DuplicateItemId { item_id } => {
                write!(f, "duplicate music-alignment item ID {item_id}")
            }
            Self::DuplicateRaterItem { item_id, rater_id } => write!(
                f,
                "duplicate music-alignment rating for item {item_id} by rater {rater_id}"
            ),
            Self::InconsistentItemGenerator { item_id } => write!(
                f,
                "item {item_id} has conflicting generator IDs across rater rows"
            ),
            Self::InconsistentItemPrediction { item_id } => write!(
                f,
                "item {item_id} has conflicting model predictions across rater rows"
            ),
            Self::InconsistentItemText { item_id } => write!(
                f,
                "item {item_id} has conflicting text metadata across listener rows"
            ),
            Self::InconsistentGeneratorName { item_id } => write!(
                f,
                "item {item_id} has conflicting generator names across listener rows"
            ),
            Self::HumanScoreOutOfRange { item_id, value } => write!(
                f,
                "XACLE 11-point score for {item_id} must be in [0, 10], got {value}"
            ),
            Self::HumanScoreNotInteger { item_id, value } => write!(
                f,
                "XACLE individual listener score for {item_id} must be an integer category, got {value}"
            ),
            Self::DuplicatePrediction { item_id } => {
                write!(f, "duplicate item-level model prediction for {item_id}")
            }
            Self::MissingPrediction { item_id } => {
                write!(f, "missing item-level model prediction for {item_id}")
            }
            Self::UnexpectedPrediction { item_id } => write!(
                f,
                "model prediction has no matching development item {item_id}"
            ),
            Self::NonFiniteHumanScore { item_id } => {
                write!(f, "human score for {item_id} is not finite")
            }
            Self::NonFiniteModelScore { item_id } => {
                write!(f, "model score for {item_id} is not finite")
            }
            Self::Csv(message) => write!(f, "music-alignment CSV parsing failed: {message}"),
            Self::MissingCsvColumn { column } => {
                write!(f, "music-alignment CSV is missing column {column}")
            }
            Self::EmptyCsvField { row, column } => write!(
                f,
                "music-alignment CSV row {row} has an empty field {column}"
            ),
            Self::InvalidCsvNumber { row, column, value } => write!(
                f,
                "music-alignment CSV row {row} field {column} is not a finite number: {value}"
            ),
            Self::TooFewObservations { group, count } => {
                write!(
                    f,
                    "alignment group {group} has {count} observations; at least 2 are required"
                )
            }
            Self::TooFewGenerators { count } => {
                write!(
                    f,
                    "generator-held-out evaluation needs at least 2 generators, got {count}"
                )
            }
            Self::ZeroVarianceHuman { group } => {
                write!(
                    f,
                    "human scores for alignment group {group} have zero variance"
                )
            }
            Self::ZeroVarianceModel { group } => {
                write!(
                    f,
                    "model scores for alignment group {group} have zero variance"
                )
            }
        }
    }
}

impl std::error::Error for MusicAlignmentError {}

/// Score alignment overall and by verified generator ID.
///
/// Every item ID must be unique in the input. If an original track appears in
/// multiple transformed variants, use distinct item IDs and a separate source
/// family ID in a dataset split manifest; this scorer's generator_id is the
/// grouping axis for per-generator reporting.
pub fn score_music_alignment(
    observations: &[MusicAlignmentObservation],
) -> Result<MusicAlignmentReport, MusicAlignmentError> {
    if observations.is_empty() {
        return Err(MusicAlignmentError::EmptyObservations);
    }

    let mut item_ids = HashSet::new();
    let mut by_generator: BTreeMap<String, Vec<MusicAlignmentObservation>> = BTreeMap::new();
    for (index, observation) in observations.iter().enumerate() {
        if observation.item_id.trim().is_empty() {
            return Err(MusicAlignmentError::EmptyItemId { index });
        }
        if observation.generator_id.trim().is_empty() {
            return Err(MusicAlignmentError::EmptyGeneratorId { index });
        }
        if !observation.human_score.is_finite() {
            return Err(MusicAlignmentError::NonFiniteHumanScore {
                item_id: observation.item_id.clone(),
            });
        }
        if !observation.model_score.is_finite() {
            return Err(MusicAlignmentError::NonFiniteModelScore {
                item_id: observation.item_id.clone(),
            });
        }
        if !item_ids.insert(observation.item_id.clone()) {
            return Err(MusicAlignmentError::DuplicateItemId {
                item_id: observation.item_id.clone(),
            });
        }
        by_generator
            .entry(observation.generator_id.clone())
            .or_default()
            .push(observation.clone());
    }

    let overall = score_group("overall", observations)?;
    let mut per_generator = BTreeMap::new();
    for (generator_id, group) in by_generator {
        let metrics = score_group(&generator_id, &group)?;
        per_generator.insert(generator_id, metrics);
    }

    let generator_count = per_generator.len();
    let generator_macro = MusicAlignmentGeneratorMacro {
        generators: generator_count,
        mean_spearman_rho: per_generator.values().map(|m| m.spearman_rho).sum::<f64>()
            / generator_count as f64,
        mean_kendall_tau_b: per_generator.values().map(|m| m.kendall_tau_b).sum::<f64>()
            / generator_count as f64,
        mean_pearson_r: per_generator.values().map(|m| m.pearson_r).sum::<f64>()
            / generator_count as f64,
        mean_absolute_error: per_generator
            .values()
            .map(|m| m.mean_absolute_error)
            .sum::<f64>()
            / generator_count as f64,
        mean_squared_error: per_generator
            .values()
            .map(|m| m.mean_squared_error)
            .sum::<f64>()
            / generator_count as f64,
        mean_root_mean_squared_error: per_generator
            .values()
            .map(|m| m.root_mean_squared_error)
            .sum::<f64>()
            / generator_count as f64,
        worst_generator_spearman_rho: per_generator
            .values()
            .map(|m| m.spearman_rho)
            .fold(f64::INFINITY, f64::min),
    };

    Ok(MusicAlignmentReport {
        overall,
        generator_macro,
        per_generator,
    })
}

/// Parse the XACLE 2027 development CSV as individual listener references.
///
/// Fixed column names follow the challenge's published development README:
/// `wave_file_name`, `text`, `listener_id`, `model_id`, and `model_name`.
/// The rating header is passed explicitly because the README describes its
/// meaning but does not specify its literal CSV token. Scores remain individual
/// 0..=10 listener labels; no averages or predictions are created here.
pub fn parse_xacle_2027_development_csv<R: Read>(
    reader: R,
    columns: &Xacle2027DevelopmentColumns,
) -> Result<Vec<Xacle2027DevelopmentReference>, MusicAlignmentError> {
    const METADATA_COLUMNS: [&str; 5] = [
        "wave_file_name",
        "text",
        "listener_id",
        "model_id",
        "model_name",
    ];
    if columns.human_score_column.trim().is_empty()
        || METADATA_COLUMNS.contains(&columns.human_score_column.as_str())
    {
        return Err(MusicAlignmentError::Csv(
            "XACLE human-score column must be non-empty and distinct from metadata columns"
                .to_owned(),
        ));
    }

    let mut csv_reader = csv::ReaderBuilder::new()
        .has_headers(true)
        .flexible(false)
        .from_reader(reader);
    let headers = csv_reader
        .headers()
        .map_err(|error| MusicAlignmentError::Csv(error.to_string()))?
        .clone();

    let mut unique_headers = HashSet::new();
    if headers.iter().any(|header| !unique_headers.insert(header)) {
        return Err(MusicAlignmentError::Csv(
            "XACLE development CSV contains duplicate header names".to_owned(),
        ));
    }

    let find_column = |name: &str| {
        headers
            .iter()
            .position(|header| header == name)
            .ok_or_else(|| MusicAlignmentError::MissingCsvColumn {
                column: name.to_owned(),
            })
    };
    let item_index = find_column("wave_file_name")?;
    let text_index = find_column("text")?;
    let rater_index = find_column("listener_id")?;
    let generator_index = find_column("model_id")?;
    let generator_name_index = find_column("model_name")?;
    let score_index = find_column(&columns.human_score_column)?;

    let mut rows = Vec::new();
    let mut seen_pairs = HashSet::new();
    let mut item_metadata: BTreeMap<String, (String, String, String)> = BTreeMap::new();
    let mut generator_names: BTreeMap<String, String> = BTreeMap::new();

    for (record_index, record) in csv_reader.records().enumerate() {
        let row = record_index + 2;
        let record = record.map_err(|error| MusicAlignmentError::Csv(error.to_string()))?;
        let required = |index: usize, name: &str| {
            record
                .get(index)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .ok_or_else(|| MusicAlignmentError::EmptyCsvField {
                    row,
                    column: name.to_owned(),
                })
        };

        let item_id = required(item_index, "wave_file_name")?.to_owned();
        let text = required(text_index, "text")?.to_owned();
        let rater_id = required(rater_index, "listener_id")?.to_owned();
        let generator_id = required(generator_index, "model_id")?.to_owned();
        let generator_name = required(generator_name_index, "model_name")?.to_owned();
        let raw_score = required(score_index, &columns.human_score_column)?;
        let human_score =
            raw_score
                .parse::<f64>()
                .map_err(|_| MusicAlignmentError::InvalidCsvNumber {
                    row,
                    column: columns.human_score_column.clone(),
                    value: raw_score.to_owned(),
                })?;

        if !human_score.is_finite() {
            return Err(MusicAlignmentError::InvalidCsvNumber {
                row,
                column: columns.human_score_column.clone(),
                value: raw_score.to_owned(),
            });
        }
        if !(0.0..=10.0).contains(&human_score) {
            return Err(MusicAlignmentError::HumanScoreOutOfRange {
                item_id,
                value: human_score,
            });
        }
        if human_score.fract().abs() > 1e-9 {
            return Err(MusicAlignmentError::HumanScoreNotInteger {
                item_id,
                value: human_score,
            });
        }
        if !seen_pairs.insert((item_id.clone(), rater_id.clone())) {
            return Err(MusicAlignmentError::DuplicateRaterItem { item_id, rater_id });
        }

        if let Some(known_name) = generator_names.get(&generator_id) {
            if known_name != &generator_name {
                return Err(MusicAlignmentError::InconsistentGeneratorName {
                    item_id: item_id.clone(),
                });
            }
        } else {
            generator_names.insert(generator_id.clone(), generator_name.clone());
        }

        if let Some((known_text, known_generator, known_generator_name)) =
            item_metadata.get(&item_id)
        {
            if known_text != &text {
                return Err(MusicAlignmentError::InconsistentItemText {
                    item_id: item_id.clone(),
                });
            }
            if known_generator != &generator_id {
                return Err(MusicAlignmentError::InconsistentItemGenerator {
                    item_id: item_id.clone(),
                });
            }
            if known_generator_name != &generator_name {
                return Err(MusicAlignmentError::InconsistentGeneratorName {
                    item_id: item_id.clone(),
                });
            }
        } else {
            item_metadata.insert(
                item_id.clone(),
                (text.clone(), generator_id.clone(), generator_name.clone()),
            );
        }

        rows.push(Xacle2027DevelopmentReference {
            item_id,
            text,
            rater_id,
            generator_id,
            generator_name,
            human_score,
        });
    }

    if rows.is_empty() {
        return Err(MusicAlignmentError::EmptyObservations);
    }
    Ok(rows)
}

pub fn join_xacle_2027_predictions(
    references: &[Xacle2027DevelopmentReference],
    predictions: &[MusicItemPrediction],
) -> Result<Xacle2027ScoredReference, MusicAlignmentError> {
    if references.is_empty() {
        return Err(MusicAlignmentError::EmptyObservations);
    }

    let mut prediction_by_item = BTreeMap::new();
    for prediction in predictions {
        if prediction.item_id.trim().is_empty() {
            return Err(MusicAlignmentError::EmptyItemId { index: 0 });
        }
        if !prediction.model_score.is_finite() {
            return Err(MusicAlignmentError::NonFiniteModelScore {
                item_id: prediction.item_id.clone(),
            });
        }
        if prediction_by_item
            .insert(prediction.item_id.clone(), prediction.model_score)
            .is_some()
        {
            return Err(MusicAlignmentError::DuplicatePrediction {
                item_id: prediction.item_id.clone(),
            });
        }
    }

    let mut reference_items = BTreeSet::new();
    let mut seen_pairs = HashSet::new();
    let mut item_metadata: BTreeMap<String, (String, String, String, f64, usize)> = BTreeMap::new();
    let mut generator_names: BTreeMap<String, String> = BTreeMap::new();

    for (index, reference) in references.iter().enumerate() {
        if reference.item_id.trim().is_empty() {
            return Err(MusicAlignmentError::EmptyItemId { index });
        }
        if reference.rater_id.trim().is_empty() {
            return Err(MusicAlignmentError::EmptyRaterId { index });
        }
        if reference.generator_id.trim().is_empty() {
            return Err(MusicAlignmentError::EmptyGeneratorId { index });
        }
        if reference.text.trim().is_empty() {
            return Err(MusicAlignmentError::EmptyCsvField {
                row: index + 1,
                column: "text".to_owned(),
            });
        }
        if reference.generator_name.trim().is_empty() {
            return Err(MusicAlignmentError::EmptyCsvField {
                row: index + 1,
                column: "model_name".to_owned(),
            });
        }
        if !reference.human_score.is_finite() {
            return Err(MusicAlignmentError::NonFiniteHumanScore {
                item_id: reference.item_id.clone(),
            });
        }
        if !(0.0..=10.0).contains(&reference.human_score) {
            return Err(MusicAlignmentError::HumanScoreOutOfRange {
                item_id: reference.item_id.clone(),
                value: reference.human_score,
            });
        }
        if reference.human_score.fract().abs() > 1e-9 {
            return Err(MusicAlignmentError::HumanScoreNotInteger {
                item_id: reference.item_id.clone(),
                value: reference.human_score,
            });
        }
        if !seen_pairs.insert((reference.item_id.clone(), reference.rater_id.clone())) {
            return Err(MusicAlignmentError::DuplicateRaterItem {
                item_id: reference.item_id.clone(),
                rater_id: reference.rater_id.clone(),
            });
        }
        reference_items.insert(reference.item_id.clone());

        if let Some(known_name) = generator_names.get(&reference.generator_id) {
            if known_name != &reference.generator_name {
                return Err(MusicAlignmentError::InconsistentGeneratorName {
                    item_id: reference.item_id.clone(),
                });
            }
        } else {
            generator_names.insert(
                reference.generator_id.clone(),
                reference.generator_name.clone(),
            );
        }

        if let Some((text, generator_id, generator_name, score_sum, count)) =
            item_metadata.get_mut(&reference.item_id)
        {
            if text.as_str() != reference.text.as_str() {
                return Err(MusicAlignmentError::InconsistentItemText {
                    item_id: reference.item_id.clone(),
                });
            }
            if generator_id.as_str() != reference.generator_id.as_str() {
                return Err(MusicAlignmentError::InconsistentItemGenerator {
                    item_id: reference.item_id.clone(),
                });
            }
            if generator_name.as_str() != reference.generator_name.as_str() {
                return Err(MusicAlignmentError::InconsistentGeneratorName {
                    item_id: reference.item_id.clone(),
                });
            }
            *score_sum += reference.human_score;
            *count += 1;
        } else {
            item_metadata.insert(
                reference.item_id.clone(),
                (
                    reference.text.clone(),
                    reference.generator_id.clone(),
                    reference.generator_name.clone(),
                    reference.human_score,
                    1,
                ),
            );
        }
    }

    for item_id in &reference_items {
        if !prediction_by_item.contains_key(item_id) {
            return Err(MusicAlignmentError::MissingPrediction {
                item_id: item_id.clone(),
            });
        }
    }
    for item_id in prediction_by_item.keys() {
        if !reference_items.contains(item_id) {
            return Err(MusicAlignmentError::UnexpectedPrediction {
                item_id: item_id.clone(),
            });
        }
    }

    let listener_rows = references
        .iter()
        .map(|reference| MusicAlignmentRaterObservation {
            item_id: reference.item_id.clone(),
            rater_id: reference.rater_id.clone(),
            generator_id: reference.generator_id.clone(),
            human_score: reference.human_score,
            model_score: prediction_by_item[&reference.item_id],
        })
        .collect::<Vec<_>>();

    let consensus_targets = item_metadata
        .into_iter()
        .map(
            |(item_id, (_text, generator_id, generator_name, score_sum, listener_count))| {
                Xacle2027ConsensusTarget {
                    item_id: item_id.clone(),
                    generator_id,
                    generator_name,
                    mean_human_score: score_sum / listener_count as f64,
                    model_score: prediction_by_item[&item_id],
                    listener_count,
                }
            },
        )
        .collect();

    Ok(Xacle2027ScoredReference {
        listener_rows,
        consensus_targets,
    })
}

/// Parse the blind XACLE evaluation CSV. The public 2027 dataset README defines
/// exactly two fields: wave_file_name and text. No generator metadata, listener
/// labels, or consensus scores are available to the predictor.
pub fn parse_xacle_2027_evaluation_csv<R: Read>(
    reader: R,
) -> Result<Vec<Xacle2027EvaluationItem>, MusicAlignmentError> {
    let mut csv_reader = csv::ReaderBuilder::new()
        .has_headers(true)
        .flexible(false)
        .from_reader(reader);
    let headers = csv_reader
        .headers()
        .map_err(|error| MusicAlignmentError::Csv(error.to_string()))?
        .clone();
    if headers.len() != 2 {
        return Err(MusicAlignmentError::Csv(
            "XACLE 2027 evaluation CSV must contain exactly wave_file_name and text".to_owned(),
        ));
    }
    let item_index = headers
        .iter()
        .position(|header| header == "wave_file_name")
        .ok_or_else(|| MusicAlignmentError::MissingCsvColumn {
            column: "wave_file_name".to_owned(),
        })?;
    let text_index = headers
        .iter()
        .position(|header| header == "text")
        .ok_or_else(|| MusicAlignmentError::MissingCsvColumn {
            column: "text".to_owned(),
        })?;

    let mut items = Vec::new();
    let mut seen = HashSet::new();
    for (record_index, record) in csv_reader.records().enumerate() {
        let row = record_index + 2;
        let record = record.map_err(|error| MusicAlignmentError::Csv(error.to_string()))?;
        let required = |index: usize, name: &str| {
            record
                .get(index)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .ok_or_else(|| MusicAlignmentError::EmptyCsvField {
                    row,
                    column: name.to_owned(),
                })
        };
        let item_id = required(item_index, "wave_file_name")?.to_owned();
        let text = required(text_index, "text")?.to_owned();
        if !seen.insert(item_id.clone()) {
            return Err(MusicAlignmentError::DuplicateItemId { item_id });
        }
        items.push(Xacle2027EvaluationItem { item_id, text });
    }
    if items.is_empty() {
        return Err(MusicAlignmentError::EmptyObservations);
    }
    Ok(items)
}

/// Render an item-ordered CSV payload for a future official submission
/// adapter. Header names are caller-supplied because the public 2027 overview
/// states CSV submission but does not publish exact prediction-column names.
pub fn render_xacle_prediction_csv(
    items: &[Xacle2027EvaluationItem],
    predictions: &[MusicItemPrediction],
    item_column: &str,
    score_column: &str,
) -> Result<String, MusicAlignmentError> {
    if item_column.trim().is_empty()
        || score_column.trim().is_empty()
        || item_column == score_column
    {
        return Err(MusicAlignmentError::Csv(
            "submission item and score column names must be non-empty and distinct".to_owned(),
        ));
    }
    if items.is_empty() || predictions.is_empty() {
        return Err(MusicAlignmentError::EmptyObservations);
    }

    let mut predictions_by_item = BTreeMap::new();
    for prediction in predictions {
        if !prediction.model_score.is_finite() {
            return Err(MusicAlignmentError::NonFiniteModelScore {
                item_id: prediction.item_id.clone(),
            });
        }
        if predictions_by_item
            .insert(prediction.item_id.clone(), prediction.model_score)
            .is_some()
        {
            return Err(MusicAlignmentError::DuplicatePrediction {
                item_id: prediction.item_id.clone(),
            });
        }
    }

    let mut item_ids = BTreeSet::new();
    for item in items {
        if !item_ids.insert(item.item_id.as_str()) {
            return Err(MusicAlignmentError::DuplicateItemId {
                item_id: item.item_id.clone(),
            });
        }
        if !predictions_by_item.contains_key(&item.item_id) {
            return Err(MusicAlignmentError::MissingPrediction {
                item_id: item.item_id.clone(),
            });
        }
    }
    for item_id in predictions_by_item.keys() {
        if !item_ids.contains(item_id.as_str()) {
            return Err(MusicAlignmentError::UnexpectedPrediction {
                item_id: item_id.clone(),
            });
        }
    }

    let mut writer = csv::WriterBuilder::new().from_writer(Vec::new());
    writer
        .write_record([item_column, score_column])
        .map_err(|error| MusicAlignmentError::Csv(error.to_string()))?;
    for item in items {
        let score = predictions_by_item[&item.item_id].to_string();
        writer
            .write_record([item.item_id.as_str(), score.as_str()])
            .map_err(|error| MusicAlignmentError::Csv(error.to_string()))?;
    }
    let bytes = writer
        .into_inner()
        .map_err(|error| MusicAlignmentError::Csv(error.to_string()))?;
    String::from_utf8(bytes).map_err(|error| MusicAlignmentError::Csv(error.to_string()))
}

/// Build leave-one-model_id-out folds directly from the XACLE development
/// listener references, before any model predictions exist. All listener rows
/// for one audio item share the same fold because the split key is the
/// provenance-verified `model_id`.
///
/// Returned indices refer to the original `references` slice. This avoids
/// requiring a prediction vector merely to freeze the generalization split.
pub fn leave_one_generator_out_xacle_folds(
    references: &[Xacle2027DevelopmentReference],
) -> Result<Vec<MusicAlignmentGeneratorFold>, MusicAlignmentError> {
    if references.is_empty() {
        return Err(MusicAlignmentError::EmptyObservations);
    }

    let mut generators = BTreeSet::new();
    let mut seen_pairs = HashSet::new();
    let mut item_generators: BTreeMap<String, (String, String, String)> = BTreeMap::new();
    let mut generator_names: BTreeMap<String, String> = BTreeMap::new();

    for (index, row) in references.iter().enumerate() {
        if row.item_id.trim().is_empty() {
            return Err(MusicAlignmentError::EmptyItemId { index });
        }
        if row.rater_id.trim().is_empty() {
            return Err(MusicAlignmentError::EmptyRaterId { index });
        }
        if row.generator_id.trim().is_empty() {
            return Err(MusicAlignmentError::EmptyGeneratorId { index });
        }
        if row.text.trim().is_empty() || row.generator_name.trim().is_empty() {
            return Err(MusicAlignmentError::EmptyCsvField {
                row: index + 1,
                column: if row.text.trim().is_empty() {
                    "text".to_owned()
                } else {
                    "model_name".to_owned()
                },
            });
        }
        if !row.human_score.is_finite() {
            return Err(MusicAlignmentError::NonFiniteHumanScore {
                item_id: row.item_id.clone(),
            });
        }
        if !(0.0..=10.0).contains(&row.human_score) {
            return Err(MusicAlignmentError::HumanScoreOutOfRange {
                item_id: row.item_id.clone(),
                value: row.human_score,
            });
        }
        if !seen_pairs.insert((row.item_id.clone(), row.rater_id.clone())) {
            return Err(MusicAlignmentError::DuplicateRaterItem {
                item_id: row.item_id.clone(),
                rater_id: row.rater_id.clone(),
            });
        }

        if let Some((text, generator_id, generator_name)) = item_generators.get(&row.item_id) {
            if text != &row.text {
                return Err(MusicAlignmentError::InconsistentItemText {
                    item_id: row.item_id.clone(),
                });
            }
            if generator_id != &row.generator_id {
                return Err(MusicAlignmentError::InconsistentItemGenerator {
                    item_id: row.item_id.clone(),
                });
            }
            if generator_name != &row.generator_name {
                return Err(MusicAlignmentError::InconsistentGeneratorName {
                    item_id: row.item_id.clone(),
                });
            }
        } else {
            item_generators.insert(
                row.item_id.clone(),
                (
                    row.text.clone(),
                    row.generator_id.clone(),
                    row.generator_name.clone(),
                ),
            );
        }

        if let Some(known_name) = generator_names.get(&row.generator_id) {
            if known_name != &row.generator_name {
                return Err(MusicAlignmentError::InconsistentGeneratorName {
                    item_id: row.item_id.clone(),
                });
            }
        } else {
            generator_names.insert(row.generator_id.clone(), row.generator_name.clone());
        }
        generators.insert(row.generator_id.clone());
    }

    if generators.len() < 2 {
        return Err(MusicAlignmentError::TooFewGenerators {
            count: generators.len(),
        });
    }

    let mut folds = Vec::with_capacity(generators.len());
    for held_out_generator_id in &generators {
        let mut train_indices = Vec::new();
        let mut test_indices = Vec::new();
        let mut train_generator_ids = BTreeSet::new();

        for (index, row) in references.iter().enumerate() {
            if &row.generator_id == held_out_generator_id {
                test_indices.push(index);
            } else {
                train_indices.push(index);
                train_generator_ids.insert(row.generator_id.clone());
            }
        }

        if train_indices.is_empty() || test_indices.is_empty() {
            return Err(MusicAlignmentError::TooFewGenerators {
                count: generators.len(),
            });
        }
        folds.push(MusicAlignmentGeneratorFold {
            held_out_generator_id: held_out_generator_id.clone(),
            train_indices,
            test_indices,
            train_generator_ids: train_generator_ids.into_iter().collect(),
            test_generator_ids: vec![held_out_generator_id.clone()],
        });
    }
    Ok(folds)
}

/// Parse long-form human listener ratings and item-level predictions from CSV.
///
/// All five column names are explicit. The parser preserves every listener
/// row, keeps raw score scales, and rejects missing/empty fields, malformed or
/// non-finite numbers. Dataset-specific licensing, generator identity
/// verification, fold assignment and source metadata remain external.
pub fn parse_music_alignment_rater_csv<R: Read>(
    reader: R,
    columns: &MusicAlignmentCsvColumns,
) -> Result<Vec<MusicAlignmentRaterObservation>, MusicAlignmentError> {
    let selected = [
        columns.item_id.as_str(),
        columns.rater_id.as_str(),
        columns.generator_id.as_str(),
        columns.human_score.as_str(),
        columns.model_score.as_str(),
    ];
    let mut unique_columns = BTreeSet::new();
    if selected
        .iter()
        .any(|column| !unique_columns.insert(*column))
    {
        return Err(MusicAlignmentError::Csv(
            "item, rater, generator, human-score and model-score columns must be distinct"
                .to_owned(),
        ));
    }

    let mut csv_reader = csv::ReaderBuilder::new()
        .has_headers(true)
        .flexible(false)
        .from_reader(reader);
    let headers = csv_reader
        .headers()
        .map_err(|error| MusicAlignmentError::Csv(error.to_string()))?
        .clone();
    let find_column = |name: &str| {
        headers
            .iter()
            .position(|header| header == name)
            .ok_or_else(|| MusicAlignmentError::MissingCsvColumn {
                column: name.to_owned(),
            })
    };
    let item_index = find_column(&columns.item_id)?;
    let rater_index = find_column(&columns.rater_id)?;
    let generator_index = find_column(&columns.generator_id)?;
    let human_index = find_column(&columns.human_score)?;
    let model_index = find_column(&columns.model_score)?;

    let mut observations = Vec::new();
    for (record_index, record) in csv_reader.records().enumerate() {
        let row = record_index + 2;
        let record = record.map_err(|error| MusicAlignmentError::Csv(error.to_string()))?;
        let required = |index: usize, name: &str| {
            record
                .get(index)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .ok_or_else(|| MusicAlignmentError::EmptyCsvField {
                    row,
                    column: name.to_owned(),
                })
        };
        let parse_number = |index: usize, name: &str| {
            let raw = required(index, name)?;
            let parsed = raw
                .parse::<f64>()
                .map_err(|_| MusicAlignmentError::InvalidCsvNumber {
                    row,
                    column: name.to_owned(),
                    value: raw.to_owned(),
                })?;
            if !parsed.is_finite() {
                return Err(MusicAlignmentError::InvalidCsvNumber {
                    row,
                    column: name.to_owned(),
                    value: raw.to_owned(),
                });
            }
            Ok(parsed)
        };

        observations.push(MusicAlignmentRaterObservation {
            item_id: required(item_index, &columns.item_id)?.to_owned(),
            rater_id: required(rater_index, &columns.rater_id)?.to_owned(),
            generator_id: required(generator_index, &columns.generator_id)?.to_owned(),
            human_score: parse_number(human_index, &columns.human_score)?,
            model_score: parse_number(model_index, &columns.model_score)?,
        });
    }

    if observations.is_empty() {
        return Err(MusicAlignmentError::EmptyObservations);
    }
    Ok(observations)
}

/// Score an item-level music-alignment predictor against every individual
/// human listener rating. Do not average listener scores before calling this
/// function: rating-level disagreements remain separate observations.
///
/// The same item may occur once per rater. Its verified generator ID and model
/// prediction must be consistent across all its listener rows.
pub fn score_music_alignment_rater_rows(
    observations: &[MusicAlignmentRaterObservation],
) -> Result<MusicAlignmentRaterReport, MusicAlignmentError> {
    if observations.is_empty() {
        return Err(MusicAlignmentError::EmptyObservations);
    }

    let mut seen_pairs = HashSet::new();
    let mut item_metadata: BTreeMap<String, (String, f64)> = BTreeMap::new();
    let mut rater_ids = BTreeSet::new();
    let mut by_generator: BTreeMap<String, Vec<MusicAlignmentRaterObservation>> = BTreeMap::new();

    for (index, observation) in observations.iter().enumerate() {
        if observation.item_id.trim().is_empty() {
            return Err(MusicAlignmentError::EmptyItemId { index });
        }
        if observation.rater_id.trim().is_empty() {
            return Err(MusicAlignmentError::EmptyRaterId { index });
        }
        if observation.generator_id.trim().is_empty() {
            return Err(MusicAlignmentError::EmptyGeneratorId { index });
        }
        if !observation.human_score.is_finite() {
            return Err(MusicAlignmentError::NonFiniteHumanScore {
                item_id: observation.item_id.clone(),
            });
        }
        if !observation.model_score.is_finite() {
            return Err(MusicAlignmentError::NonFiniteModelScore {
                item_id: observation.item_id.clone(),
            });
        }
        if !seen_pairs.insert((observation.item_id.clone(), observation.rater_id.clone())) {
            return Err(MusicAlignmentError::DuplicateRaterItem {
                item_id: observation.item_id.clone(),
                rater_id: observation.rater_id.clone(),
            });
        }

        if let Some((generator_id, model_score)) = item_metadata.get(&observation.item_id) {
            if generator_id != &observation.generator_id {
                return Err(MusicAlignmentError::InconsistentItemGenerator {
                    item_id: observation.item_id.clone(),
                });
            }
            if (model_score - observation.model_score).abs() > 1e-12 {
                return Err(MusicAlignmentError::InconsistentItemPrediction {
                    item_id: observation.item_id.clone(),
                });
            }
        } else {
            item_metadata.insert(
                observation.item_id.clone(),
                (observation.generator_id.clone(), observation.model_score),
            );
        }

        rater_ids.insert(observation.rater_id.clone());
        by_generator
            .entry(observation.generator_id.clone())
            .or_default()
            .push(observation.clone());
    }

    let overall = score_group("all_listener_ratings", observations)?;
    let mut per_generator = BTreeMap::new();
    for (generator_id, group) in by_generator {
        per_generator.insert(generator_id.clone(), score_group(&generator_id, &group)?);
    }

    let generator_count = per_generator.len();
    let generator_macro = MusicAlignmentGeneratorMacro {
        generators: generator_count,
        mean_spearman_rho: per_generator.values().map(|m| m.spearman_rho).sum::<f64>()
            / generator_count as f64,
        mean_kendall_tau_b: per_generator.values().map(|m| m.kendall_tau_b).sum::<f64>()
            / generator_count as f64,
        mean_pearson_r: per_generator.values().map(|m| m.pearson_r).sum::<f64>()
            / generator_count as f64,
        mean_absolute_error: per_generator
            .values()
            .map(|m| m.mean_absolute_error)
            .sum::<f64>()
            / generator_count as f64,
        mean_squared_error: per_generator
            .values()
            .map(|m| m.mean_squared_error)
            .sum::<f64>()
            / generator_count as f64,
        mean_root_mean_squared_error: per_generator
            .values()
            .map(|m| m.root_mean_squared_error)
            .sum::<f64>()
            / generator_count as f64,
        worst_generator_spearman_rho: per_generator
            .values()
            .map(|m| m.spearman_rho)
            .fold(f64::INFINITY, f64::min),
    };

    Ok(MusicAlignmentRaterReport {
        items: item_metadata.len(),
        raters: rater_ids.len(),
        ratings: observations.len(),
        overall,
        generator_macro,
        per_generator,
    })
}

/// Aggregate listener-level rows into one mean target per item, then score
/// against those consensus targets. This is appropriate only when the
/// benchmark's official protocol specifies mean human scores (as XACLE 2026
/// did). The separate rater-level report should still be retained for
/// disagreement-aware analysis; consensus aggregation must never overwrite it.
pub fn score_music_alignment_consensus(
    observations: &[MusicAlignmentRaterObservation],
) -> Result<MusicAlignmentConsensusReport, MusicAlignmentError> {
    let _rater_level_validation = score_music_alignment_rater_rows(observations)?;

    let mut by_item: BTreeMap<String, (String, f64, f64, usize)> = BTreeMap::new();
    for observation in observations {
        let entry = by_item.entry(observation.item_id.clone()).or_insert((
            observation.generator_id.clone(),
            observation.model_score,
            0.0,
            0,
        ));
        entry.2 += observation.human_score;
        entry.3 += 1;
    }

    let mut targets = Vec::with_capacity(by_item.len());
    let mut aggregate_observations = Vec::with_capacity(by_item.len());
    let mut total_ratings = 0usize;
    for (item_id, (generator_id, model_score, score_sum, listener_count)) in by_item {
        let mean_human_score = score_sum / listener_count as f64;
        total_ratings += listener_count;
        targets.push(MusicAlignmentConsensusTarget {
            item_id: item_id.clone(),
            generator_id: generator_id.clone(),
            mean_human_score,
            model_score,
            listener_count,
        });
        aggregate_observations.push(MusicAlignmentObservation {
            item_id,
            generator_id,
            human_score: mean_human_score,
            model_score,
        });
    }

    let items = targets.len();
    let alignment = score_music_alignment(&aggregate_observations)?;
    Ok(MusicAlignmentConsensusReport {
        items,
        ratings: total_ratings,
        mean_listeners_per_item: total_ratings as f64 / items as f64,
        targets,
        alignment,
    })
}

/// Construct one fold per generator. Every sample from the held-out synthesis
/// system goes to test, while every other generator goes to train. This is the
/// direct protocol for evaluating generalization to unseen generation systems.
///
/// This function only constructs indices; it does not train a model or inspect
/// scores to decide the split. Dataset adapters must authenticate generator IDs
/// from provenance metadata and preserve related prompt/model-version groups.
pub fn leave_one_generator_out_folds(
    observations: &[MusicAlignmentObservation],
) -> Result<Vec<MusicAlignmentGeneratorFold>, MusicAlignmentError> {
    if observations.is_empty() {
        return Err(MusicAlignmentError::EmptyObservations);
    }

    let mut generators = BTreeSet::new();
    let mut item_ids = HashSet::new();
    for (index, observation) in observations.iter().enumerate() {
        if observation.item_id.trim().is_empty() {
            return Err(MusicAlignmentError::EmptyItemId { index });
        }
        if observation.generator_id.trim().is_empty() {
            return Err(MusicAlignmentError::EmptyGeneratorId { index });
        }
        if !observation.human_score.is_finite() {
            return Err(MusicAlignmentError::NonFiniteHumanScore {
                item_id: observation.item_id.clone(),
            });
        }
        if !observation.model_score.is_finite() {
            return Err(MusicAlignmentError::NonFiniteModelScore {
                item_id: observation.item_id.clone(),
            });
        }
        if !item_ids.insert(observation.item_id.clone()) {
            return Err(MusicAlignmentError::DuplicateItemId {
                item_id: observation.item_id.clone(),
            });
        }
        generators.insert(observation.generator_id.clone());
    }

    if generators.len() < 2 {
        return Err(MusicAlignmentError::TooFewGenerators {
            count: generators.len(),
        });
    }

    let mut folds = Vec::with_capacity(generators.len());
    for held_out_generator_id in &generators {
        let mut train_indices = Vec::new();
        let mut test_indices = Vec::new();
        let mut train_generator_ids = BTreeSet::new();

        for (index, observation) in observations.iter().enumerate() {
            if &observation.generator_id == held_out_generator_id {
                test_indices.push(index);
            } else {
                train_indices.push(index);
                train_generator_ids.insert(observation.generator_id.clone());
            }
        }

        if train_indices.is_empty() || test_indices.is_empty() {
            return Err(MusicAlignmentError::TooFewGenerators {
                count: generators.len(),
            });
        }

        folds.push(MusicAlignmentGeneratorFold {
            held_out_generator_id: held_out_generator_id.clone(),
            train_indices,
            test_indices,
            train_generator_ids: train_generator_ids.into_iter().collect(),
            test_generator_ids: vec![held_out_generator_id.clone()],
        });
    }

    Ok(folds)
}

fn score_group(
    group_id: &str,
    observations: &[impl ObservationScores],
) -> Result<MusicAlignmentMetrics, MusicAlignmentError> {
    if observations.len() < 2 {
        return Err(MusicAlignmentError::TooFewObservations {
            group: group_id.to_owned(),
            count: observations.len(),
        });
    }

    let human: Vec<f64> = observations
        .iter()
        .map(ObservationScores::human_score)
        .collect();
    let model: Vec<f64> = observations
        .iter()
        .map(ObservationScores::model_score)
        .collect();
    let human_ranks = average_ranks(&human);
    let model_ranks = average_ranks(&model);

    let pearson_r = pearson(&human, &model).ok_or_else(|| {
        if is_constant(&human) {
            MusicAlignmentError::ZeroVarianceHuman {
                group: group_id.to_owned(),
            }
        } else {
            MusicAlignmentError::ZeroVarianceModel {
                group: group_id.to_owned(),
            }
        }
    })?;
    let spearman_rho = pearson(&human_ranks, &model_ranks).ok_or_else(|| {
        if human_ranks.iter().all(|value| *value == human_ranks[0]) {
            MusicAlignmentError::ZeroVarianceHuman {
                group: group_id.to_owned(),
            }
        } else {
            MusicAlignmentError::ZeroVarianceModel {
                group: group_id.to_owned(),
            }
        }
    })?;
    let kendall_tau_b = kendall_tau_b(&human, &model).ok_or_else(|| {
        if human.iter().all(|value| *value == human[0]) {
            MusicAlignmentError::ZeroVarianceHuman {
                group: group_id.to_owned(),
            }
        } else {
            MusicAlignmentError::ZeroVarianceModel {
                group: group_id.to_owned(),
            }
        }
    })?;

    let absolute_error = human
        .iter()
        .zip(&model)
        .map(|(target, prediction)| (target - prediction).abs())
        .collect::<Vec<_>>();
    let squared_error = human
        .iter()
        .zip(&model)
        .map(|(target, prediction)| (target - prediction).powi(2))
        .sum::<f64>();
    let mean_absolute_error = absolute_error.iter().sum::<f64>() / observations.len() as f64;
    let mean_squared_error = squared_error / observations.len() as f64;
    let root_mean_squared_error = mean_squared_error.sqrt();

    Ok(MusicAlignmentMetrics {
        observations: observations.len(),
        spearman_rho,
        kendall_tau_b,
        pearson_r,
        mean_absolute_error,
        mean_squared_error,
        root_mean_squared_error,
    })
}

trait ObservationScores {
    fn human_score(&self) -> f64;
    fn model_score(&self) -> f64;
}

impl ObservationScores for MusicAlignmentObservation {
    fn human_score(&self) -> f64 {
        self.human_score
    }

    fn model_score(&self) -> f64 {
        self.model_score
    }
}

impl ObservationScores for MusicAlignmentRaterObservation {
    fn human_score(&self) -> f64 {
        self.human_score
    }

    fn model_score(&self) -> f64 {
        self.model_score
    }
}

fn is_constant(values: &[f64]) -> bool {
    values
        .first()
        .is_some_and(|first| values.iter().all(|value| value == first))
}

fn average_ranks(values: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|left, right| values[*left].total_cmp(&values[*right]));

    let mut ranks = vec![0.0; values.len()];
    let mut start = 0;
    while start < order.len() {
        let mut end = start + 1;
        while end < order.len() && values[order[start]] == values[order[end]] {
            end += 1;
        }
        let average_rank = ((start + 1 + end) as f64) / 2.0;
        for &ordered_index in order.iter().take(end).skip(start) {
            ranks[ordered_index] = average_rank;
        }
        start = end;
    }
    ranks
}

fn pearson(left: &[f64], right: &[f64]) -> Option<f64> {
    if left.len() != right.len() || left.len() < 2 {
        return None;
    }
    let left_mean = left.iter().sum::<f64>() / left.len() as f64;
    let right_mean = right.iter().sum::<f64>() / right.len() as f64;
    let mut covariance = 0.0;
    let mut left_variance = 0.0;
    let mut right_variance = 0.0;
    for (left_value, right_value) in left.iter().zip(right) {
        let left_delta = left_value - left_mean;
        let right_delta = right_value - right_mean;
        covariance += left_delta * right_delta;
        left_variance += left_delta.powi(2);
        right_variance += right_delta.powi(2);
    }
    let denominator = (left_variance * right_variance).sqrt();
    (denominator > 1e-15).then_some(covariance / denominator)
}

/// Kendall's tau-b accounts for ties in either human or model scores.
#[allow(clippy::needless_range_loop)]
fn kendall_tau_b(left: &[f64], right: &[f64]) -> Option<f64> {
    if left.len() != right.len() || left.len() < 2 {
        return None;
    }
    let mut concordant: f64 = 0.0;
    let mut discordant: f64 = 0.0;
    let mut ties_left_only: f64 = 0.0;
    let mut ties_right_only: f64 = 0.0;
    for left_index in 0..left.len() {
        for right_index in (left_index + 1)..left.len() {
            let left_order = left[left_index].total_cmp(&left[right_index]);
            let right_order = right[left_index].total_cmp(&right[right_index]);
            match (left_order, right_order) {
                (std::cmp::Ordering::Equal, std::cmp::Ordering::Equal) => {}
                (std::cmp::Ordering::Equal, _) => ties_left_only += 1.0,
                (_, std::cmp::Ordering::Equal) => ties_right_only += 1.0,
                (left_order, right_order) if left_order == right_order => concordant += 1.0,
                _ => discordant += 1.0,
            }
        }
    }
    let denominator = ((concordant + discordant + ties_left_only)
        * (concordant + discordant + ties_right_only))
        .sqrt();
    (denominator > 1e-15).then_some((concordant - discordant) / denominator)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn observation(
        item_id: &str,
        generator_id: &str,
        human_score: f64,
        model_score: f64,
    ) -> MusicAlignmentObservation {
        MusicAlignmentObservation {
            item_id: item_id.to_owned(),
            generator_id: generator_id.to_owned(),
            human_score,
            model_score,
        }
    }

    #[test]
    fn perfect_and_inverse_rankings_are_separated() {
        let perfect = vec![
            observation("a", "g1", 0.1, 0.1),
            observation("b", "g1", 0.5, 0.5),
            observation("c", "g1", 0.9, 0.9),
        ];
        let perfect_metrics = score_music_alignment(&perfect).unwrap().overall;
        assert!((perfect_metrics.spearman_rho - 1.0).abs() < 1e-12);
        assert!((perfect_metrics.kendall_tau_b - 1.0).abs() < 1e-12);
        assert!((perfect_metrics.pearson_r - 1.0).abs() < 1e-12);
        assert!(perfect_metrics.mean_absolute_error.abs() < 1e-12);
        assert!(perfect_metrics.mean_squared_error.abs() < 1e-12);
        assert!(perfect_metrics.root_mean_squared_error.abs() < 1e-12);

        let inverse = vec![
            observation("a", "g1", 0.1, 0.9),
            observation("b", "g1", 0.5, 0.5),
            observation("c", "g1", 0.9, 0.1),
        ];
        let inverse_metrics = score_music_alignment(&inverse).unwrap().overall;
        assert!((inverse_metrics.spearman_rho + 1.0).abs() < 1e-12);
        assert!((inverse_metrics.kendall_tau_b + 1.0).abs() < 1e-12);
        assert!((inverse_metrics.pearson_r + 1.0).abs() < 1e-12);
    }

    #[test]
    fn mean_squared_error_is_reported_separately_from_root_mse() {
        let values = vec![
            observation("a", "g1", 0.0, 1.0),
            observation("b", "g1", 1.0, 3.0),
        ];
        let metrics = score_music_alignment(&values).unwrap().overall;
        assert!((metrics.mean_squared_error - 2.5).abs() < 1e-12);
        assert!((metrics.root_mean_squared_error - 2.5_f64.sqrt()).abs() < 1e-12);
        assert!(
            (metrics.root_mean_squared_error.powi(2) - metrics.mean_squared_error).abs() < 1e-12
        );
    }

    #[test]
    fn kendall_tau_b_corrects_for_ties() {
        let values = vec![
            observation("a", "g1", 0.1, 0.1),
            observation("b", "g1", 0.1, 0.4),
            observation("c", "g1", 0.8, 0.8),
            observation("d", "g1", 0.9, 0.8),
        ];
        let metrics = score_music_alignment(&values).unwrap().overall;
        assert!(metrics.kendall_tau_b.is_finite());
        assert!(metrics.kendall_tau_b > 0.0);
        assert!(metrics.kendall_tau_b <= 1.0);
    }

    #[test]
    fn per_generator_metrics_expose_group_disagreement() {
        let values = vec![
            observation("a1", "generator-a", 0.1, 0.1),
            observation("a2", "generator-a", 0.5, 0.5),
            observation("a3", "generator-a", 0.9, 0.9),
            observation("b1", "generator-b", 0.1, 0.9),
            observation("b2", "generator-b", 0.5, 0.5),
            observation("b3", "generator-b", 0.9, 0.1),
        ];
        let report = score_music_alignment(&values).unwrap();
        assert_eq!(report.overall.observations, 6);
        assert_eq!(report.per_generator["generator-a"].spearman_rho, 1.0);
        assert_eq!(report.per_generator["generator-b"].spearman_rho, -1.0);
    }

    fn music_csv_columns() -> MusicAlignmentCsvColumns {
        MusicAlignmentCsvColumns {
            item_id: "item_id".to_owned(),
            rater_id: "listener_id".to_owned(),
            generator_id: "generator_id".to_owned(),
            human_score: "human_score".to_owned(),
            model_score: "prediction".to_owned(),
        }
    }

    #[test]
    fn music_csv_adapter_preserves_all_listener_rows_and_score_scale() {
        let csv = "item_id,listener_id,generator_id,human_score,prediction\ntrack-1,l1,gen-a,2,4.5\ntrack-1,l2,gen-a,9,4.5\ntrack-2,l1,gen-a,6,7.0\n";
        let rows = parse_music_alignment_rater_csv(csv.as_bytes(), &music_csv_columns()).unwrap();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].human_score, 2.0);
        assert_eq!(rows[1].human_score, 9.0);
        assert_eq!(rows[0].model_score, 4.5);
        assert_eq!(rows[1].model_score, 4.5);
    }

    #[test]
    fn music_csv_adapter_rejects_missing_empty_and_non_finite_fields() {
        let missing = "item_id,listener_id,human_score,prediction\ntrack-1,l1,2,4.5\n";
        assert!(matches!(
            parse_music_alignment_rater_csv(missing.as_bytes(), &music_csv_columns()),
            Err(MusicAlignmentError::MissingCsvColumn { .. })
        ));

        let empty =
            "item_id,listener_id,generator_id,human_score,prediction\ntrack-1,l1,gen-a,,4.5\n";
        assert!(matches!(
            parse_music_alignment_rater_csv(empty.as_bytes(), &music_csv_columns()),
            Err(MusicAlignmentError::EmptyCsvField { .. })
        ));

        let non_finite =
            "item_id,listener_id,generator_id,human_score,prediction\ntrack-1,l1,gen-a,NaN,4.5\n";
        assert!(matches!(
            parse_music_alignment_rater_csv(non_finite.as_bytes(), &music_csv_columns()),
            Err(MusicAlignmentError::InvalidCsvNumber { .. })
        ));
    }

    #[test]
    fn music_csv_adapter_rejects_duplicate_column_mappings() {
        let columns = MusicAlignmentCsvColumns {
            item_id: "id".to_owned(),
            rater_id: "id".to_owned(),
            generator_id: "generator".to_owned(),
            human_score: "human".to_owned(),
            model_score: "prediction".to_owned(),
        };
        let csv = "id,generator,human,prediction\ntrack-1,gen-a,2,4.5\n";
        assert!(matches!(
            parse_music_alignment_rater_csv(csv.as_bytes(), &columns),
            Err(MusicAlignmentError::Csv(_))
        ));
    }

    fn xacle_dev_columns() -> Xacle2027DevelopmentColumns {
        Xacle2027DevelopmentColumns::new("score")
    }

    #[test]
    fn xacle_2027_development_adapter_preserves_raters_and_model_provenance() {
        let csv = "wave_file_name,text,listener_id,model_id,model_name,score\na.wav,A sunny beach,l1,model-a,Generator A,2\na.wav,A sunny beach,l2,model-a,Generator A,9\nb.wav,A piano solo,l1,model-a,Generator A,4\nb.wav,A piano solo,l2,model-a,Generator A,8\n";
        let references =
            parse_xacle_2027_development_csv(csv.as_bytes(), &xacle_dev_columns()).unwrap();
        assert_eq!(references.len(), 4);
        assert_eq!(references[0].item_id, "a.wav");
        assert_eq!(references[0].generator_id, "model-a");
        assert_eq!(references[0].generator_name, "Generator A");
        assert_eq!(references[0].human_score, 2.0);
        assert_eq!(references[1].human_score, 9.0);

        let joined = join_xacle_2027_predictions(
            &references,
            &[
                MusicItemPrediction {
                    item_id: "a.wav".to_owned(),
                    model_score: 5.5,
                },
                MusicItemPrediction {
                    item_id: "b.wav".to_owned(),
                    model_score: 6.0,
                },
            ],
        )
        .unwrap();
        assert_eq!(joined.listener_rows.len(), 4);
        assert_eq!(joined.consensus_targets.len(), 2);
        assert_eq!(joined.consensus_targets[0].mean_human_score, 5.5);
        assert_eq!(joined.consensus_targets[1].mean_human_score, 6.0);
    }

    #[test]
    fn xacle_prediction_join_does_not_require_two_items_per_generator() {
        let references = vec![
            Xacle2027DevelopmentReference {
                item_id: "single.wav".to_owned(),
                text: "One song".to_owned(),
                rater_id: "listener-a".to_owned(),
                generator_id: "rare-model".to_owned(),
                generator_name: "Rare Model".to_owned(),
                human_score: 3.0,
            },
            Xacle2027DevelopmentReference {
                item_id: "single.wav".to_owned(),
                text: "One song".to_owned(),
                rater_id: "listener-b".to_owned(),
                generator_id: "rare-model".to_owned(),
                generator_name: "Rare Model".to_owned(),
                human_score: 8.0,
            },
        ];
        let joined = join_xacle_2027_predictions(
            &references,
            &[MusicItemPrediction {
                item_id: "single.wav".to_owned(),
                model_score: 6.0,
            }],
        )
        .unwrap();
        assert_eq!(joined.listener_rows.len(), 2);
        assert_eq!(joined.consensus_targets.len(), 1);
        assert_eq!(joined.consensus_targets[0].mean_human_score, 5.5);
        assert_eq!(joined.consensus_targets[0].listener_count, 2);
    }

    #[test]
    fn xacle_generator_folds_are_frozen_from_metadata_before_prediction() {
        let references = vec![
            Xacle2027DevelopmentReference {
                item_id: "a.wav".to_owned(),
                text: "A song".to_owned(),
                rater_id: "l1".to_owned(),
                generator_id: "model-a".to_owned(),
                generator_name: "Generator A".to_owned(),
                human_score: 2.0,
            },
            Xacle2027DevelopmentReference {
                item_id: "a.wav".to_owned(),
                text: "A song".to_owned(),
                rater_id: "l2".to_owned(),
                generator_id: "model-a".to_owned(),
                generator_name: "Generator A".to_owned(),
                human_score: 8.0,
            },
            Xacle2027DevelopmentReference {
                item_id: "b.wav".to_owned(),
                text: "Another song".to_owned(),
                rater_id: "l1".to_owned(),
                generator_id: "model-b".to_owned(),
                generator_name: "Generator B".to_owned(),
                human_score: 3.0,
            },
            Xacle2027DevelopmentReference {
                item_id: "b.wav".to_owned(),
                text: "Another song".to_owned(),
                rater_id: "l2".to_owned(),
                generator_id: "model-b".to_owned(),
                generator_name: "Generator B".to_owned(),
                human_score: 7.0,
            },
        ];
        let folds = leave_one_generator_out_xacle_folds(&references).unwrap();
        assert_eq!(folds.len(), 2);
        for fold in folds {
            let held_out_ids: BTreeSet<_> = fold
                .test_indices
                .iter()
                .map(|index| references[*index].item_id.as_str())
                .collect();
            for item_id in held_out_ids {
                assert!(fold.test_indices.iter().all(|index| {
                    references[*index].item_id != item_id
                        || references[*index].generator_id == fold.held_out_generator_id
                }));
                assert!(
                    !fold
                        .train_indices
                        .iter()
                        .any(|index| { references[*index].item_id == item_id })
                );
            }
            assert!(fold.test_generator_ids == vec![fold.held_out_generator_id.clone()]);
        }
    }

    #[test]
    fn xacle_2027_development_adapter_rejects_wrong_scale_and_metadata_drift() {
        let out_of_range = "wave_file_name,text,listener_id,model_id,model_name,score\na.wav,A song,l1,model-a,Generator A,11\na.wav,A song,l2,model-a,Generator A,9\n";
        assert!(matches!(
            parse_xacle_2027_development_csv(out_of_range.as_bytes(), &xacle_dev_columns()),
            Err(MusicAlignmentError::HumanScoreOutOfRange { .. })
        ));

        let drift = "wave_file_name,text,listener_id,model_id,model_name,score\na.wav,A song,l1,model-a,Generator A,2\na.wav,A song,l2,model-b,Generator B,9\n";
        assert!(matches!(
            parse_xacle_2027_development_csv(drift.as_bytes(), &xacle_dev_columns()),
            Err(MusicAlignmentError::InconsistentItemGenerator { .. })
        ));

        let model_name_drift = "wave_file_name,text,listener_id,model_id,model_name,score\na.wav,A song,l1,model-a,Generator A,2\nb.wav,Another song,l2,model-a,Generator B,9\n";
        assert!(matches!(
            parse_xacle_2027_development_csv(model_name_drift.as_bytes(), &xacle_dev_columns()),
            Err(MusicAlignmentError::InconsistentGeneratorName { .. })
        ));

        let fractional = "wave_file_name,text,listener_id,model_id,model_name,score\na.wav,A song,l1,model-a,Generator A,2.5\n";
        assert!(matches!(
            parse_xacle_2027_development_csv(fractional.as_bytes(), &xacle_dev_columns()),
            Err(MusicAlignmentError::HumanScoreNotInteger { .. })
        ));

        let score_alias = "wave_file_name,text,listener_id,model_id,model_name,score\na.wav,A song,l1,model-a,Generator A,2\n";
        assert!(matches!(
            parse_xacle_2027_development_csv(
                score_alias.as_bytes(),
                &Xacle2027DevelopmentColumns::new("text")
            ),
            Err(MusicAlignmentError::Csv(_))
        ));
    }

    #[test]
    fn xacle_join_fails_closed_on_missing_duplicate_and_extra_predictions() {
        let csv = "wave_file_name,text,listener_id,model_id,model_name,score\na.wav,A song,l1,model-a,Generator A,2\na.wav,A song,l2,model-a,Generator A,9\nb.wav,A piano,l1,model-a,Generator A,4\nb.wav,A piano,l2,model-a,Generator A,8\n";
        let references =
            parse_xacle_2027_development_csv(csv.as_bytes(), &xacle_dev_columns()).unwrap();

        let missing = vec![MusicItemPrediction {
            item_id: "a.wav".to_owned(),
            model_score: 5.0,
        }];
        assert!(matches!(
            join_xacle_2027_predictions(&references, &missing),
            Err(MusicAlignmentError::MissingPrediction { .. })
        ));

        let duplicate = vec![
            MusicItemPrediction {
                item_id: "a.wav".to_owned(),
                model_score: 5.0,
            },
            MusicItemPrediction {
                item_id: "a.wav".to_owned(),
                model_score: 5.5,
            },
            MusicItemPrediction {
                item_id: "b.wav".to_owned(),
                model_score: 6.0,
            },
        ];
        assert!(matches!(
            join_xacle_2027_predictions(&references, &duplicate),
            Err(MusicAlignmentError::DuplicatePrediction { .. })
        ));

        let extra = vec![
            MusicItemPrediction {
                item_id: "a.wav".to_owned(),
                model_score: 5.0,
            },
            MusicItemPrediction {
                item_id: "b.wav".to_owned(),
                model_score: 6.0,
            },
            MusicItemPrediction {
                item_id: "extra.wav".to_owned(),
                model_score: 7.0,
            },
        ];
        assert!(matches!(
            join_xacle_2027_predictions(&references, &extra),
            Err(MusicAlignmentError::UnexpectedPrediction { .. })
        ));
    }

    #[test]
    fn xacle_2027_blind_evaluation_parser_and_submission_writer_preserve_item_order() {
        let csv = "wave_file_name,text\n13500.wav,A guitar riff\n13501.wav,Rain on a roof\n";
        let items = parse_xacle_2027_evaluation_csv(csv.as_bytes()).unwrap();
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].item_id, "13500.wav");
        assert_eq!(items[1].text, "Rain on a roof");

        let payload = render_xacle_prediction_csv(
            &items,
            &[
                MusicItemPrediction {
                    item_id: "13501.wav".to_owned(),
                    model_score: 7.25,
                },
                MusicItemPrediction {
                    item_id: "13500.wav".to_owned(),
                    model_score: 6.5,
                },
            ],
            "wave_file_name",
            "predicted_score",
        )
        .unwrap();
        assert_eq!(
            payload,
            "wave_file_name,predicted_score\n13500.wav,6.5\n13501.wav,7.25\n"
        );

        let labels_leaked = "wave_file_name,text,model_id\n13500.wav,A guitar riff,model-a\n";
        assert!(matches!(
            parse_xacle_2027_evaluation_csv(labels_leaked.as_bytes()),
            Err(MusicAlignmentError::Csv(_))
        ));
    }

    fn rater_observation(
        item_id: &str,
        rater_id: &str,
        generator_id: &str,
        human_score: f64,
        model_score: f64,
    ) -> MusicAlignmentRaterObservation {
        MusicAlignmentRaterObservation {
            item_id: item_id.to_owned(),
            rater_id: rater_id.to_owned(),
            generator_id: generator_id.to_owned(),
            human_score,
            model_score,
        }
    }

    #[test]
    fn rater_level_scorer_preserves_listener_disagreement() {
        let rows = vec![
            rater_observation("item-a", "r1", "gen-a", 1.0, 5.0),
            rater_observation("item-a", "r2", "gen-a", 9.0, 5.0),
            rater_observation("item-b", "r1", "gen-a", 4.0, 6.0),
            rater_observation("item-b", "r2", "gen-a", 8.0, 6.0),
        ];
        let report = score_music_alignment_rater_rows(&rows).unwrap();
        assert_eq!(report.items, 2);
        assert_eq!(report.raters, 2);
        assert_eq!(report.ratings, 4);
        assert_eq!(report.overall.observations, 4);
        assert_eq!(report.per_generator["gen-a"].observations, 4);
    }

    #[test]
    fn consensus_scorer_uses_item_means_without_discarding_rater_counts() {
        let rows = vec![
            rater_observation("item-a", "r1", "gen-a", 1.0, 2.0),
            rater_observation("item-a", "r2", "gen-a", 9.0, 2.0),
            rater_observation("item-b", "r1", "gen-a", 4.0, 8.0),
            rater_observation("item-b", "r2", "gen-a", 8.0, 8.0),
        ];
        let report = score_music_alignment_consensus(&rows).unwrap();
        assert_eq!(report.items, 2);
        assert_eq!(report.ratings, 4);
        assert_eq!(report.mean_listeners_per_item, 2.0);
        assert_eq!(report.targets[0].mean_human_score, 5.0);
        assert_eq!(report.targets[0].listener_count, 2);
        assert_eq!(report.alignment.overall.observations, 2);
    }

    #[test]
    fn consensus_aggregation_is_separate_from_rater_level_evaluation() {
        let rows = vec![
            rater_observation("item-a", "r1", "gen-a", 1.0, 5.0),
            rater_observation("item-a", "r2", "gen-a", 9.0, 5.0),
            rater_observation("item-b", "r1", "gen-a", 4.0, 6.0),
            rater_observation("item-b", "r2", "gen-a", 8.0, 6.0),
        ];
        let rater_level = score_music_alignment_rater_rows(&rows).unwrap();
        let consensus = score_music_alignment_consensus(&rows).unwrap();
        assert_eq!(rater_level.overall.observations, 4);
        assert_eq!(consensus.alignment.overall.observations, 2);
        assert_ne!(
            rater_level.overall.mean_absolute_error,
            consensus.alignment.overall.mean_absolute_error
        );
    }

    #[test]
    fn consensus_scorer_propagates_duplicate_and_inconsistent_provenance_errors() {
        let duplicate = vec![
            rater_observation("item-a", "r1", "gen-a", 1.0, 5.0),
            rater_observation("item-a", "r1", "gen-a", 2.0, 5.0),
        ];
        assert!(matches!(
            score_music_alignment_consensus(&duplicate),
            Err(MusicAlignmentError::DuplicateRaterItem { .. })
        ));
    }

    #[test]
    fn rater_level_scorer_rejects_duplicate_and_inconsistent_item_rows() {
        let duplicate = vec![
            rater_observation("item-a", "r1", "gen-a", 1.0, 5.0),
            rater_observation("item-a", "r1", "gen-a", 2.0, 5.0),
        ];
        assert!(matches!(
            score_music_alignment_rater_rows(&duplicate),
            Err(MusicAlignmentError::DuplicateRaterItem { .. })
        ));

        let conflicting_generator = vec![
            rater_observation("item-a", "r1", "gen-a", 1.0, 5.0),
            rater_observation("item-a", "r2", "gen-b", 2.0, 5.0),
        ];
        assert!(matches!(
            score_music_alignment_rater_rows(&conflicting_generator),
            Err(MusicAlignmentError::InconsistentItemGenerator { .. })
        ));

        let conflicting_prediction = vec![
            rater_observation("item-a", "r1", "gen-a", 1.0, 5.0),
            rater_observation("item-a", "r2", "gen-a", 2.0, 6.0),
        ];
        assert!(matches!(
            score_music_alignment_rater_rows(&conflicting_prediction),
            Err(MusicAlignmentError::InconsistentItemPrediction { .. })
        ));
    }

    #[test]
    fn rater_level_scorer_rejects_single_listener_and_non_finite_rows() {
        let one_row = vec![rater_observation("item-a", "r1", "gen-a", 1.0, 5.0)];
        assert!(matches!(
            score_music_alignment_rater_rows(&one_row),
            Err(MusicAlignmentError::TooFewObservations { .. })
        ));

        let non_finite = vec![
            rater_observation("item-a", "r1", "gen-a", 1.0, 5.0),
            rater_observation("item-b", "r2", "gen-a", f64::NAN, 6.0),
        ];
        assert!(matches!(
            score_music_alignment_rater_rows(&non_finite),
            Err(MusicAlignmentError::NonFiniteHumanScore { .. })
        ));
    }

    #[test]
    fn generator_macro_exposes_worst_group_failure() {
        let values = vec![
            observation("a1", "generator-a", 0.1, 0.1),
            observation("a2", "generator-a", 0.5, 0.5),
            observation("a3", "generator-a", 0.9, 0.9),
            observation("b1", "generator-b", 0.1, 0.9),
            observation("b2", "generator-b", 0.5, 0.5),
            observation("b3", "generator-b", 0.9, 0.1),
        ];
        let report = score_music_alignment(&values).unwrap();
        assert_eq!(report.generator_macro.generators, 2);
        assert!(report.generator_macro.mean_spearman_rho.abs() < 1e-12);
        assert!((report.generator_macro.worst_generator_spearman_rho + 1.0).abs() < 1e-12);
        assert!(report.overall.spearman_rho.abs() < 1e-12);
    }

    #[test]
    fn leave_one_generator_out_keeps_each_system_entirely_in_one_partition() {
        let values = vec![
            observation("a1", "generator-a", 0.1, 0.1),
            observation("a2", "generator-a", 0.2, 0.2),
            observation("b1", "generator-b", 0.3, 0.3),
            observation("b2", "generator-b", 0.4, 0.4),
            observation("c1", "generator-c", 0.5, 0.5),
            observation("c2", "generator-c", 0.6, 0.6),
        ];
        let folds = leave_one_generator_out_folds(&values).unwrap();
        assert_eq!(folds.len(), 3);
        for fold in folds {
            assert_eq!(
                fold.test_generator_ids,
                vec![fold.held_out_generator_id.clone()]
            );
            assert!(
                !fold
                    .train_generator_ids
                    .contains(&fold.held_out_generator_id)
            );
            assert!(!fold.train_indices.is_empty());
            assert!(!fold.test_indices.is_empty());
            for &index in &fold.train_indices {
                assert_ne!(values[index].generator_id, fold.held_out_generator_id);
            }
            for &index in &fold.test_indices {
                assert_eq!(values[index].generator_id, fold.held_out_generator_id);
            }
        }
    }

    #[test]
    fn leave_one_generator_out_rejects_single_generator_and_invalid_provenance() {
        let one_generator = vec![
            observation("a1", "generator-a", 0.1, 0.1),
            observation("a2", "generator-a", 0.2, 0.2),
        ];
        assert!(matches!(
            leave_one_generator_out_folds(&one_generator),
            Err(MusicAlignmentError::TooFewGenerators { count: 1 })
        ));

        let empty_generator = vec![
            observation("a1", "generator-a", 0.1, 0.1),
            observation("b1", " ", 0.2, 0.2),
        ];
        assert!(matches!(
            leave_one_generator_out_folds(&empty_generator),
            Err(MusicAlignmentError::EmptyGeneratorId { .. })
        ));
    }

    #[test]
    fn music_alignment_report_is_invariant_to_input_row_order() {
        let values = vec![
            observation("a1", "gen-a", 0.25, 0.50),
            observation("a2", "gen-a", 0.50, 0.75),
            observation("a3", "gen-a", 0.75, 0.50),
            observation("b1", "gen-b", 0.25, 0.75),
            observation("b2", "gen-b", 0.50, 0.25),
            observation("b3", "gen-b", 0.75, 0.50),
        ];
        let first = score_music_alignment(&values).unwrap();
        let mut reversed = values.clone();
        reversed.reverse();
        let second = score_music_alignment(&reversed).unwrap();
        assert_eq!(first, second);
    }

    #[test]
    fn music_alignment_positive_affine_rescaling_preserves_ranks_and_scales_errors() {
        let original = vec![
            observation("a", "gen-a", 0.0, 0.25),
            observation("b", "gen-a", 1.0, 1.5),
            observation("c", "gen-a", 2.0, 1.75),
            observation("d", "gen-a", 3.0, 2.5),
        ];
        let transformed = vec![
            observation("a", "gen-a", 3.0, 3.5),
            observation("b", "gen-a", 5.0, 6.0),
            observation("c", "gen-a", 7.0, 6.5),
            observation("d", "gen-a", 9.0, 8.0),
        ];
        let first = score_music_alignment(&original).unwrap().overall;
        let second = score_music_alignment(&transformed).unwrap().overall;

        assert!((first.spearman_rho - second.spearman_rho).abs() < 1e-12);
        assert!((first.kendall_tau_b - second.kendall_tau_b).abs() < 1e-12);
        assert!((first.pearson_r - second.pearson_r).abs() < 1e-12);
        assert!((second.mean_absolute_error - 2.0 * first.mean_absolute_error).abs() < 1e-12);
        assert!((second.mean_squared_error - 4.0 * first.mean_squared_error).abs() < 1e-12);
        assert!(
            (second.root_mean_squared_error - 2.0 * first.root_mean_squared_error).abs() < 1e-12
        );
    }

    #[test]
    fn anonymizing_generator_ids_does_not_change_metric_values() {
        let original = vec![
            observation("a1", "public-generator-a", 0.1, 0.2),
            observation("a2", "public-generator-a", 0.5, 0.4),
            observation("a3", "public-generator-a", 0.9, 0.8),
            observation("b1", "public-generator-b", 0.1, 0.8),
            observation("b2", "public-generator-b", 0.5, 0.6),
            observation("b3", "public-generator-b", 0.9, 0.2),
        ];
        let anonymized = vec![
            observation("a1", "group-1", 0.1, 0.2),
            observation("a2", "group-1", 0.5, 0.4),
            observation("a3", "group-1", 0.9, 0.8),
            observation("b1", "group-2", 0.1, 0.8),
            observation("b2", "group-2", 0.5, 0.6),
            observation("b3", "group-2", 0.9, 0.2),
        ];
        let first = score_music_alignment(&original).unwrap();
        let second = score_music_alignment(&anonymized).unwrap();
        assert_eq!(first.overall, second.overall);
        assert_eq!(first.generator_macro, second.generator_macro);
        assert_eq!(
            first.per_generator["public-generator-a"],
            second.per_generator["group-1"]
        );
        assert_eq!(
            first.per_generator["public-generator-b"],
            second.per_generator["group-2"]
        );
    }

    #[test]
    fn invalid_ids_duplicates_and_non_finite_scores_fail_closed() {
        let duplicate = vec![
            observation("same", "g1", 0.1, 0.1),
            observation("same", "g1", 0.2, 0.2),
        ];
        assert!(matches!(
            score_music_alignment(&duplicate),
            Err(MusicAlignmentError::DuplicateItemId { .. })
        ));
        let non_finite = vec![
            observation("a", "g1", 0.1, 0.1),
            observation("b", "g1", 0.2, f64::NAN),
        ];
        assert!(matches!(
            score_music_alignment(&non_finite),
            Err(MusicAlignmentError::NonFiniteModelScore { .. })
        ));
    }

    #[test]
    fn insufficient_generator_group_fails_instead_of_disappearing() {
        let values = vec![
            observation("a1", "g1", 0.1, 0.1),
            observation("a2", "g1", 0.2, 0.2),
            observation("b1", "g2", 0.4, 0.4),
        ];
        assert!(matches!(
            score_music_alignment(&values),
            Err(MusicAlignmentError::TooFewObservations { .. })
        ));
    }
}
