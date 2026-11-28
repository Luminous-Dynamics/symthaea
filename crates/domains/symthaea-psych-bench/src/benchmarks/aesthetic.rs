// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
//! Pluralistic and personalized ordinal aesthetics scoring primitives.
//!
//! These are evaluator-side point-estimate scorers, not a complete benchmark,
//! not human-normed results, and not a universal model of beauty. Ratings use
//! zero-based ordinal categories. The population scorer evaluates a predicted
//! distribution against multiple ratings per item; the personalized scorer
//! evaluates a distinct prediction for each (item, rater) pair.
//!
//! Confidence intervals must be computed at the correct sampling unit
//! (participant/rater and item), e.g. with a two-way cluster bootstrap. Treating
//! every rating as independent will generally understate uncertainty.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt;
use std::io::Read;

/// One human ordinal rating for one item by one rater.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrdinalRating {
    pub item_id: String,
    pub rater_id: String,
    /// Zero-based ordinal category in [0, category_count).
    pub category: usize,
}

/// Explicit header mapping for a long-form rating export.
///
/// The rating offset is supplied by the dataset adapter (commonly 0 for
/// zero-based ratings or 1 for one-based ratings). It is never guessed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrdinalCsvColumns {
    pub item_id: String,
    pub rater_id: String,
    pub rating: String,
    pub rating_offset: usize,
}

/// One population-level predicted distribution for an item.
///
/// This asks: "What distribution of human ratings should this item receive?"
/// It does not claim that all raters share the same preference.
#[derive(Debug, Clone, PartialEq)]
pub struct PopulationOrdinalPrediction {
    pub item_id: String,
    /// Probabilities in ascending category order; must sum to one.
    pub probabilities: Vec<f64>,
}

/// One personalized prediction for a particular rater-item pair.
///
/// This asks: "What rating is this identified participant likely to give?"
#[derive(Debug, Clone, PartialEq)]
pub struct PersonalizedOrdinalPrediction {
    pub item_id: String,
    pub rater_id: String,
    /// Probabilities in ascending category order; must sum to one.
    pub probabilities: Vec<f64>,
}

/// Population-level distribution prediction metrics.
///
/// Brier and log loss are calculated at rating-row level. Earth mover distance
/// compares each item's predicted rating distribution with its empirical
/// multi-rater distribution, then macro-averages across items.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PopulationOrdinalMetrics {
    pub items: usize,
    pub raters: usize,
    pub ratings: usize,
    /// Mean multiclass Brier score; lower is better.
    pub brier_score: f64,
    /// Mean negative log probability of the observed category; lower is better.
    pub log_loss: f64,
    /// Modal-category accuracy; secondary and not a distributional score.
    pub modal_accuracy: f64,
    /// Mean normalized ordinal Earth mover distance; lower is better.
    pub mean_item_earth_mover_distance: f64,
}

/// Rater-conditioned prediction metrics for known users.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PersonalizedOrdinalMetrics {
    pub items: usize,
    pub raters: usize,
    pub ratings: usize,
    /// Mean multiclass Brier score; lower is better.
    pub brier_score: f64,
    /// Mean negative log probability of the observed category; lower is better.
    pub log_loss: f64,
    /// Modal-category accuracy; secondary and not a distributional score.
    pub modal_accuracy: f64,
}

/// Invalid scorer input. Errors are fail-closed: malformed or incomplete
/// predictions are never silently dropped, clamped, or imputed.
#[derive(Debug, Clone, PartialEq)]
pub enum OrdinalScoringError {
    EmptyRatings,
    EmptyPredictions,
    TooFewCategories { category_count: usize },
    RatingOutOfRange {
        item_id: String,
        rater_id: String,
        category: usize,
        category_count: usize,
    },
    DuplicateRating { item_id: String, rater_id: String },
    DuplicatePopulationPrediction { item_id: String },
    DuplicatePersonalizedPrediction { item_id: String, rater_id: String },
    MissingPopulationPrediction { item_id: String },
    UnexpectedPopulationPrediction { item_id: String },
    MissingPersonalizedPrediction { item_id: String, rater_id: String },
    UnexpectedPersonalizedPrediction { item_id: String, rater_id: String },
    ProbabilityCountMismatch {
        item_id: String,
        expected: usize,
        actual: usize,
    },
    InvalidProbability {
        item_id: String,
        index: usize,
        value: f64,
    },
    ProbabilityMassMismatch { item_id: String, sum: f64 },
    Csv(String),
    MissingCsvColumn { column: String },
    DuplicateCsvColumnSelection,
    EmptyCsvField { row: usize, column: String },
    InvalidCsvInteger { row: usize, column: String, value: String },
    CsvRatingOutOfRange {
        row: usize,
        value: usize,
        rating_offset: usize,
        category_count: usize,
    },
}

impl fmt::Display for OrdinalScoringError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyRatings => write!(f, "at least one human rating is required"),
            Self::EmptyPredictions => write!(f, "at least one prediction is required"),
            Self::TooFewCategories { category_count } => {
                write!(f, "category_count must be at least 2, got {category_count}")
            }
            Self::RatingOutOfRange {
                item_id,
                rater_id,
                category,
                category_count,
            } => write!(
                f,
                "rating {category} for item {item_id} by rater {rater_id} is outside 0..{category_count}"
            ),
            Self::DuplicateRating { item_id, rater_id } => {
                write!(f, "duplicate rating for item {item_id} by rater {rater_id}")
            }
            Self::DuplicatePopulationPrediction { item_id } => {
                write!(f, "duplicate population prediction for item {item_id}")
            }
            Self::DuplicatePersonalizedPrediction { item_id, rater_id } => write!(
                f,
                "duplicate personalized prediction for item {item_id} by rater {rater_id}"
            ),
            Self::MissingPopulationPrediction { item_id } => {
                write!(f, "missing population prediction for item {item_id}")
            }
            Self::UnexpectedPopulationPrediction { item_id } => {
                write!(f, "population prediction has no human ratings for item {item_id}")
            }
            Self::MissingPersonalizedPrediction { item_id, rater_id } => write!(
                f,
                "missing personalized prediction for item {item_id} by rater {rater_id}"
            ),
            Self::UnexpectedPersonalizedPrediction { item_id, rater_id } => write!(
                f,
                "personalized prediction has no matching rating for item {item_id} by rater {rater_id}"
            ),
            Self::ProbabilityCountMismatch {
                item_id,
                expected,
                actual,
            } => write!(
                f,
                "prediction for item {item_id} has {actual} probabilities; expected {expected}"
            ),
            Self::InvalidProbability {
                item_id,
                index,
                value,
            } => write!(
                f,
                "probability {index} for item {item_id} is invalid: {value}"
            ),
            Self::ProbabilityMassMismatch { item_id, sum } => write!(
                f,
                "probabilities for item {item_id} sum to {sum}, expected 1"
            ),
            Self::Csv(message) => write!(f, "CSV parsing failed: {message}"),
            Self::MissingCsvColumn { column } => {
                write!(f, "CSV is missing required column {column}")
            }
            Self::DuplicateCsvColumnSelection => {
                write!(f, "item, rater and rating column names must be distinct")
            }
            Self::EmptyCsvField { row, column } => {
                write!(f, "CSV row {row} has an empty required field {column}")
            }
            Self::InvalidCsvInteger { row, column, value } => write!(
                f,
                "CSV row {row} field {column} is not an integer: {value}"
            ),
            Self::CsvRatingOutOfRange {
                row,
                value,
                rating_offset,
                category_count,
            } => write!(
                f,
                "CSV row {row} rating {value} with offset {rating_offset} is outside {category_count} categories"
            ),
        }
    }
}

impl std::error::Error for OrdinalScoringError {}


/// Split strategy for human aesthetic-rating evaluation.
///
/// Stimulus group IDs are supplied by the dataset adapter. For modified
/// versions of a base scene, use the shared base-scene ID rather than each
/// variant's unique image ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrdinalSplitStrategy {
    ParticipantHeldOut,
    StimulusGroupHeldOut,
    CrossedParticipantAndStimulus,
}

/// Deterministic row-index assignment. Crossed splits put off-diagonal rows
/// into `excluded_indices` rather than leaking one group dimension into
/// either the training or crossed test set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrdinalGroupedSplit {
    pub train_indices: Vec<usize>,
    pub test_indices: Vec<usize>,
    pub excluded_indices: Vec<usize>,
    pub train_rater_ids: Vec<String>,
    pub test_rater_ids: Vec<String>,
    pub train_stimulus_group_ids: Vec<String>,
    pub test_stimulus_group_ids: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum OrdinalSplitError {
    EmptyRatings,
    GroupCountMismatch { ratings: usize, stimulus_groups: usize },
    EmptyItemId { row: usize },
    EmptyStimulusGroup { row: usize },
    EmptyRaterId { row: usize },
    InconsistentStimulusGrouping { item_id: String },
    DuplicateRaterItem { item_id: String, rater_id: String },
    InvalidHoldoutFraction(f64),
    EmptyTrainingPartition,
    EmptyTestPartition,
}

impl fmt::Display for OrdinalSplitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyRatings => write!(f, "at least one rating is required for grouped splitting"),
            Self::GroupCountMismatch { ratings, stimulus_groups } => write!(
                f,
                "stimulus-group mapping has {stimulus_groups} rows but {ratings} ratings were supplied"
            ),
            Self::EmptyItemId { row } => write!(f, "item ID at row {row} must not be empty"),
            Self::EmptyStimulusGroup { row } => {
                write!(f, "stimulus-group ID at row {row} must not be empty")
            }
            Self::InconsistentStimulusGrouping { item_id } => write!(
                f,
                "item {item_id} maps to more than one stimulus-group ID"
            ),
            Self::EmptyRaterId { row } => write!(f, "rater ID at row {row} must not be empty"),
            Self::DuplicateRaterItem { item_id, rater_id } => {
                write!(f, "duplicate rating for item {item_id} by rater {rater_id}")
            }
            Self::InvalidHoldoutFraction(value) => write!(
                f,
                "holdout_fraction must be finite and strictly between 0 and 1, got {value}"
            ),
            Self::EmptyTrainingPartition => write!(f, "grouped split produced no training rows"),
            Self::EmptyTestPartition => write!(f, "grouped split produced no test rows"),
        }
    }
}

impl std::error::Error for OrdinalSplitError {}

/// Build a deterministic group-aware train/test partition.
///
/// `stimulus_group_ids` has one entry per rating row. Multiple item IDs can
/// share a group ID (e.g. manipulated MSC variants derived from one base
/// scene). Assignment uses stable hashing plus the caller's seed, not runtime
/// hash randomization. A split that produces an empty train or test partition
/// fails closed; callers should adjust the holdout fraction or fixture size.
pub fn build_ordinal_grouped_split(
    ratings: &[OrdinalRating],
    stimulus_group_ids: &[String],
    strategy: OrdinalSplitStrategy,
    holdout_fraction: f64,
    seed: u64,
) -> Result<OrdinalGroupedSplit, OrdinalSplitError> {
    if ratings.is_empty() {
        return Err(OrdinalSplitError::EmptyRatings);
    }
    if stimulus_group_ids.len() != ratings.len() {
        return Err(OrdinalSplitError::GroupCountMismatch {
            ratings: ratings.len(),
            stimulus_groups: stimulus_group_ids.len(),
        });
    }
    if !holdout_fraction.is_finite() || !(0.0..1.0).contains(&holdout_fraction) {
        return Err(OrdinalSplitError::InvalidHoldoutFraction(holdout_fraction));
    }

    let mut seen_pairs = HashSet::new();
    let mut rater_assignment = HashMap::new();
    let mut stimulus_assignment = HashMap::new();
    let mut item_to_group = HashMap::new();
    for (index, (rating, group_id)) in ratings.iter().zip(stimulus_group_ids).enumerate() {
        if rating.item_id.trim().is_empty() {
            return Err(OrdinalSplitError::EmptyItemId { row: index });
        }
        if rating.rater_id.trim().is_empty() {
            return Err(OrdinalSplitError::EmptyRaterId { row: index });
        }
        if group_id.trim().is_empty() {
            return Err(OrdinalSplitError::EmptyStimulusGroup { row: index });
        }
        if !seen_pairs.insert((rating.item_id.clone(), rating.rater_id.clone())) {
            return Err(OrdinalSplitError::DuplicateRaterItem {
                item_id: rating.item_id.clone(),
                rater_id: rating.rater_id.clone(),
            });
        }
        if let Some(existing_group) = item_to_group.get(&rating.item_id) {
            if existing_group != group_id {
                return Err(OrdinalSplitError::InconsistentStimulusGrouping {
                    item_id: rating.item_id.clone(),
                });
            }
        } else {
            item_to_group.insert(rating.item_id.clone(), group_id.clone());
        }

        rater_assignment.entry(rating.rater_id.clone()).or_insert_with(|| {
            stable_group_is_held_out(&rating.rater_id, seed ^ 0xA0761D6478BD642F, holdout_fraction)
        });
        stimulus_assignment.entry(group_id.clone()).or_insert_with(|| {
            stable_group_is_held_out(group_id, seed ^ 0xE7037ED1A0B428DB, holdout_fraction)
        });
    }

    let mut result = OrdinalGroupedSplit {
        train_indices: Vec::new(),
        test_indices: Vec::new(),
        excluded_indices: Vec::new(),
        train_rater_ids: Vec::new(),
        test_rater_ids: Vec::new(),
        train_stimulus_group_ids: Vec::new(),
        test_stimulus_group_ids: Vec::new(),
    };
    let mut train_raters = BTreeSet::new();
    let mut test_raters = BTreeSet::new();
    let mut train_groups = BTreeSet::new();
    let mut test_groups = BTreeSet::new();

    for (index, (rating, group_id)) in ratings.iter().zip(stimulus_group_ids).enumerate() {
        let rater_test = rater_assignment[&rating.rater_id];
        let stimulus_test = stimulus_assignment[group_id];
        let partition = match strategy {
            OrdinalSplitStrategy::ParticipantHeldOut => {
                if rater_test { 1 } else { 0 }
            }
            OrdinalSplitStrategy::StimulusGroupHeldOut => {
                if stimulus_test { 1 } else { 0 }
            }
            OrdinalSplitStrategy::CrossedParticipantAndStimulus => match (rater_test, stimulus_test) {
                (false, false) => 0,
                (true, true) => 1,
                _ => 2,
            },
        };

        match partition {
            0 => {
                result.train_indices.push(index);
                train_raters.insert(rating.rater_id.clone());
                train_groups.insert(group_id.clone());
            }
            1 => {
                result.test_indices.push(index);
                test_raters.insert(rating.rater_id.clone());
                test_groups.insert(group_id.clone());
            }
            _ => result.excluded_indices.push(index),
        }
    }

    if result.train_indices.is_empty() {
        return Err(OrdinalSplitError::EmptyTrainingPartition);
    }
    if result.test_indices.is_empty() {
        return Err(OrdinalSplitError::EmptyTestPartition);
    }

    result.train_rater_ids = train_raters.into_iter().collect();
    result.test_rater_ids = test_raters.into_iter().collect();
    result.train_stimulus_group_ids = train_groups.into_iter().collect();
    result.test_stimulus_group_ids = test_groups.into_iter().collect();
    Ok(result)
}

fn stable_group_is_held_out(group_id: &str, seed: u64, holdout_fraction: f64) -> bool {
    let mut hash = 0xcbf29ce484222325_u64 ^ seed;
    for byte in group_id.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    let mut mixed = hash.wrapping_add(0x9e3779b97f4a7c15);
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d049bb133111eb);
    mixed ^= mixed >> 31;
    let unit = (mixed >> 11) as f64 / ((1_u64 << 53) as f64);
    unit < holdout_fraction
}

const PROBABILITY_SUM_TOLERANCE: f64 = 1e-6;
const LOG_LOSS_FLOOR: f64 = 1e-15;

/// Read a canonical long-form item/rater/ordinal-rating CSV.
///
/// This adapter deliberately does not assume a provider's column names,
/// rating scale origin, missing-value semantics, or participant identifiers.
/// Those are supplied explicitly in `columns`. Each input row is preserved as
/// one rater-item observation. Empty fields, duplicate rater-item keys,
/// malformed integers, and categories outside the declared scale fail closed.
///
/// The returned category is always zero-based. Dataset-specific joins,
/// exclusions, licence metadata, participant folds, and stimulus grouping
/// remain the responsibility of the dataset adapter that calls this parser.
pub fn parse_ordinal_ratings_csv<R: Read>(
    reader: R,
    columns: &OrdinalCsvColumns,
    category_count: usize,
) -> Result<Vec<OrdinalRating>, OrdinalScoringError> {
    if category_count < 2 {
        return Err(OrdinalScoringError::TooFewCategories { category_count });
    }
    if columns.item_id == columns.rater_id
        || columns.item_id == columns.rating
        || columns.rater_id == columns.rating
    {
        return Err(OrdinalScoringError::DuplicateCsvColumnSelection);
    }

    let mut csv_reader = csv::ReaderBuilder::new()
        .has_headers(true)
        .flexible(false)
        .from_reader(reader);
    let headers = csv_reader
        .headers()
        .map_err(|error| OrdinalScoringError::Csv(error.to_string()))?
        .clone();

    let find_column = |name: &str| {
        headers
            .iter()
            .position(|header| header == name)
            .ok_or_else(|| OrdinalScoringError::MissingCsvColumn {
                column: name.to_owned(),
            })
    };
    let item_index = find_column(&columns.item_id)?;
    let rater_index = find_column(&columns.rater_id)?;
    let rating_index = find_column(&columns.rating)?;

    let mut ratings = Vec::new();
    let mut seen = HashSet::new();
    for (record_index, record) in csv_reader.records().enumerate() {
        let row = record_index + 2; // one-based CSV row including the header
        let record =
            record.map_err(|error| OrdinalScoringError::Csv(error.to_string()))?;
        let required_field = |index: usize, name: &str| {
            record
                .get(index)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .ok_or_else(|| OrdinalScoringError::EmptyCsvField {
                    row,
                    column: name.to_owned(),
                })
        };

        let item_id = required_field(item_index, &columns.item_id)?.to_owned();
        let rater_id = required_field(rater_index, &columns.rater_id)?.to_owned();
        let rating_raw = required_field(rating_index, &columns.rating)?;
        let rating_value = rating_raw.parse::<usize>().map_err(|_| {
            OrdinalScoringError::InvalidCsvInteger {
                row,
                column: columns.rating.clone(),
                value: rating_raw.to_owned(),
            }
        })?;
        let category = rating_value.checked_sub(columns.rating_offset).ok_or_else(|| {
            OrdinalScoringError::CsvRatingOutOfRange {
                row,
                value: rating_value,
                rating_offset: columns.rating_offset,
                category_count,
            }
        })?;
        if category >= category_count {
            return Err(OrdinalScoringError::CsvRatingOutOfRange {
                row,
                value: rating_value,
                rating_offset: columns.rating_offset,
                category_count,
            });
        }

        if !seen.insert((item_id.clone(), rater_id.clone())) {
            return Err(OrdinalScoringError::DuplicateRating { item_id, rater_id });
        }
        ratings.push(OrdinalRating {
            item_id,
            rater_id,
            category,
        });
    }

    if ratings.is_empty() {
        return Err(OrdinalScoringError::EmptyRatings);
    }
    Ok(ratings)
}


/// Score population-level ordinal distributions against all observed ratings.
///
/// Ratings are retained as participant/item observations. The empirical
/// distribution is not collapsed to a mean before calculating Brier or log
/// loss, so disagreement between raters remains visible. EMD is normalized to
/// [0, 1] for equally spaced ordinal categories.
///
/// Predictions must cover exactly the set of rated items.
pub fn score_population_ordinal(
    ratings: &[OrdinalRating],
    predictions: &[PopulationOrdinalPrediction],
    category_count: usize,
) -> Result<PopulationOrdinalMetrics, OrdinalScoringError> {
    validate_common_inputs(ratings, category_count)?;
    if predictions.is_empty() {
        return Err(OrdinalScoringError::EmptyPredictions);
    }

    let mut prediction_by_item: HashMap<String, Vec<f64>> = HashMap::new();
    for prediction in predictions {
        validate_probabilities(&prediction.item_id, &prediction.probabilities, category_count)?;
        if prediction_by_item
            .insert(prediction.item_id.clone(), prediction.probabilities.clone())
            .is_some()
        {
            return Err(OrdinalScoringError::DuplicatePopulationPrediction {
                item_id: prediction.item_id.clone(),
            });
        }
    }

    let mut ratings_by_item: HashMap<String, Vec<usize>> = HashMap::new();
    let mut seen_pairs: HashSet<(String, String)> = HashSet::new();
    let mut raters = HashSet::new();
    let mut brier_sum = 0.0;
    let mut log_loss_sum = 0.0;
    let mut modal_correct = 0usize;

    for rating in ratings {
        let pair = (rating.item_id.clone(), rating.rater_id.clone());
        if !seen_pairs.insert(pair) {
            return Err(OrdinalScoringError::DuplicateRating {
                item_id: rating.item_id.clone(),
                rater_id: rating.rater_id.clone(),
            });
        }
        raters.insert(rating.rater_id.clone());
        ratings_by_item
            .entry(rating.item_id.clone())
            .or_default()
            .push(rating.category);

        let probabilities = prediction_by_item.get(&rating.item_id).ok_or_else(|| {
            OrdinalScoringError::MissingPopulationPrediction {
                item_id: rating.item_id.clone(),
            }
        })?;
        brier_sum += multiclass_brier(probabilities, rating.category);
        log_loss_sum += -probabilities[rating.category].max(LOG_LOSS_FLOOR).ln();
        if modal_category(probabilities) == rating.category {
            modal_correct += 1;
        }
    }

    for item_id in prediction_by_item.keys() {
        if !ratings_by_item.contains_key(item_id) {
            return Err(OrdinalScoringError::UnexpectedPopulationPrediction {
                item_id: item_id.clone(),
            });
        }
    }

    let mut emd_sum = 0.0;
    for (item_id, observed_categories) in &ratings_by_item {
        let probabilities = &prediction_by_item[item_id];
        emd_sum += ordinal_earth_mover_distance(probabilities, observed_categories, category_count);
    }

    let rating_count = ratings.len() as f64;
    let item_count = ratings_by_item.len();

    Ok(PopulationOrdinalMetrics {
        items: item_count,
        raters: raters.len(),
        ratings: ratings.len(),
        brier_score: brier_sum / rating_count,
        log_loss: log_loss_sum / rating_count,
        modal_accuracy: modal_correct as f64 / rating_count,
        mean_item_earth_mover_distance: emd_sum / item_count as f64,
    })
}

/// Score user-conditioned ordinal predictions against exact rater-item matches.
///
/// This is the known-user personalization track. An unseen-user evaluation
/// should instead use a population prior or a separately trained cold-start
/// model and be reported as a different protocol.
pub fn score_personalized_ordinal(
    ratings: &[OrdinalRating],
    predictions: &[PersonalizedOrdinalPrediction],
    category_count: usize,
) -> Result<PersonalizedOrdinalMetrics, OrdinalScoringError> {
    validate_common_inputs(ratings, category_count)?;
    if predictions.is_empty() {
        return Err(OrdinalScoringError::EmptyPredictions);
    }

    let mut prediction_by_pair: HashMap<(String, String), Vec<f64>> = HashMap::new();
    for prediction in predictions {
        validate_probabilities(&prediction.item_id, &prediction.probabilities, category_count)?;
        let pair = (prediction.item_id.clone(), prediction.rater_id.clone());
        if prediction_by_pair
            .insert(pair, prediction.probabilities.clone())
            .is_some()
        {
            return Err(OrdinalScoringError::DuplicatePersonalizedPrediction {
                item_id: prediction.item_id.clone(),
                rater_id: prediction.rater_id.clone(),
            });
        }
    }

    let mut seen_pairs: HashSet<(String, String)> = HashSet::new();
    let mut items = HashSet::new();
    let mut raters = HashSet::new();
    let mut brier_sum = 0.0;
    let mut log_loss_sum = 0.0;
    let mut modal_correct = 0usize;

    for rating in ratings {
        let pair = (rating.item_id.clone(), rating.rater_id.clone());
        if !seen_pairs.insert(pair.clone()) {
            return Err(OrdinalScoringError::DuplicateRating {
                item_id: rating.item_id.clone(),
                rater_id: rating.rater_id.clone(),
            });
        }
        items.insert(rating.item_id.clone());
        raters.insert(rating.rater_id.clone());

        let probabilities = prediction_by_pair.get(&pair).ok_or_else(|| {
            OrdinalScoringError::MissingPersonalizedPrediction {
                item_id: rating.item_id.clone(),
                rater_id: rating.rater_id.clone(),
            }
        })?;
        brier_sum += multiclass_brier(probabilities, rating.category);
        log_loss_sum += -probabilities[rating.category].max(LOG_LOSS_FLOOR).ln();
        if modal_category(probabilities) == rating.category {
            modal_correct += 1;
        }
    }

    for (item_id, rater_id) in prediction_by_pair.keys() {
        if !seen_pairs.contains(&(item_id.clone(), rater_id.clone())) {
            return Err(OrdinalScoringError::UnexpectedPersonalizedPrediction {
                item_id: item_id.clone(),
                rater_id: rater_id.clone(),
            });
        }
    }

    let rating_count = ratings.len() as f64;
    Ok(PersonalizedOrdinalMetrics {
        items: items.len(),
        raters: raters.len(),
        ratings: ratings.len(),
        brier_score: brier_sum / rating_count,
        log_loss: log_loss_sum / rating_count,
        modal_accuracy: modal_correct as f64 / rating_count,
    })
}

fn validate_common_inputs(
    ratings: &[OrdinalRating],
    category_count: usize,
) -> Result<(), OrdinalScoringError> {
    if ratings.is_empty() {
        return Err(OrdinalScoringError::EmptyRatings);
    }
    if category_count < 2 {
        return Err(OrdinalScoringError::TooFewCategories { category_count });
    }
    for rating in ratings {
        if rating.category >= category_count {
            return Err(OrdinalScoringError::RatingOutOfRange {
                item_id: rating.item_id.clone(),
                rater_id: rating.rater_id.clone(),
                category: rating.category,
                category_count,
            });
        }
    }
    Ok(())
}

fn validate_probabilities(
    item_id: &str,
    probabilities: &[f64],
    category_count: usize,
) -> Result<(), OrdinalScoringError> {
    if probabilities.len() != category_count {
        return Err(OrdinalScoringError::ProbabilityCountMismatch {
            item_id: item_id.to_owned(),
            expected: category_count,
            actual: probabilities.len(),
        });
    }
    let mut sum = 0.0;
    for (index, &value) in probabilities.iter().enumerate() {
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(OrdinalScoringError::InvalidProbability {
                item_id: item_id.to_owned(),
                index,
                value,
            });
        }
        sum += value;
    }
    if (sum - 1.0).abs() > PROBABILITY_SUM_TOLERANCE {
        return Err(OrdinalScoringError::ProbabilityMassMismatch {
            item_id: item_id.to_owned(),
            sum,
        });
    }
    Ok(())
}

fn multiclass_brier(probabilities: &[f64], observed_category: usize) -> f64 {
    probabilities
        .iter()
        .enumerate()
        .map(|(index, probability)| {
            let outcome = if index == observed_category { 1.0 } else { 0.0 };
            (probability - outcome).powi(2)
        })
        .sum()
}

fn modal_category(probabilities: &[f64]) -> usize {
    probabilities
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .map(|(index, _)| index)
        .unwrap_or(0)
}

fn ordinal_earth_mover_distance(
    predicted: &[f64],
    observed: &[usize],
    category_count: usize,
) -> f64 {
    let mut observed_counts = vec![0usize; category_count];
    for &category in observed {
        observed_counts[category] += 1;
    }

    let observed_count = observed.len() as f64;
    let mut predicted_cdf = 0.0;
    let mut observed_cdf = 0.0;
    let mut distance = 0.0;
    for index in 0..(category_count - 1) {
        predicted_cdf += predicted[index];
        observed_cdf += observed_counts[index] as f64 / observed_count;
        distance += (predicted_cdf - observed_cdf).abs();
    }
    distance / (category_count - 1) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rating(item: &str, rater: &str, category: usize) -> OrdinalRating {
        OrdinalRating {
            item_id: item.to_owned(),
            rater_id: rater.to_owned(),
            category,
        }
    }

    fn csv_columns(rating_offset: usize) -> OrdinalCsvColumns {
        OrdinalCsvColumns {
            item_id: "item_id".to_owned(),
            rater_id: "rater_id".to_owned(),
            rating: "rating".to_owned(),
            rating_offset,
        }
    }

    fn split_fixture() -> (Vec<OrdinalRating>, Vec<String>) {
        let mut ratings = Vec::new();
        let mut groups = Vec::new();
        for item in 0..40 {
            let item_id = format!("item-{item}");
            let group_id = format!("base-scene-{}", item / 2);
            for rater in 0..20 {
                ratings.push(rating(&item_id, &format!("rater-{rater}"), item % 5));
                groups.push(group_id.clone());
            }
        }
        (ratings, groups)
    }

    #[test]
    fn participant_split_has_no_rater_leakage_and_is_reproducible() {
        let (ratings, groups) = split_fixture();
        let first = build_ordinal_grouped_split(
            &ratings,
            &groups,
            OrdinalSplitStrategy::ParticipantHeldOut,
            0.25,
            42,
        )
        .unwrap();
        let second = build_ordinal_grouped_split(
            &ratings,
            &groups,
            OrdinalSplitStrategy::ParticipantHeldOut,
            0.25,
            42,
        )
        .unwrap();
        assert_eq!(first, second);
        assert!(first.train_rater_ids.iter().all(|id| !first.test_rater_ids.contains(id)));
        assert!(!first.train_indices.is_empty());
        assert!(!first.test_indices.is_empty());
    }

    #[test]
    fn stimulus_group_split_keeps_related_variants_together() {
        let (ratings, groups) = split_fixture();
        let split = build_ordinal_grouped_split(
            &ratings,
            &groups,
            OrdinalSplitStrategy::StimulusGroupHeldOut,
            0.25,
            7,
        )
        .unwrap();
        assert!(split
            .train_stimulus_group_ids
            .iter()
            .all(|id| !split.test_stimulus_group_ids.contains(id)));
        for (index, group_id) in groups.iter().enumerate() {
            if split.test_indices.contains(&index) {
                assert!(split.test_stimulus_group_ids.contains(group_id));
                assert!(!split.train_stimulus_group_ids.contains(group_id));
            }
        }
        assert_eq!(ratings.len(), split.train_indices.len() + split.test_indices.len());
    }

    #[test]
    fn crossed_split_holds_out_both_raters_and_stimulus_families() {
        let (ratings, groups) = split_fixture();
        let split = build_ordinal_grouped_split(
            &ratings,
            &groups,
            OrdinalSplitStrategy::CrossedParticipantAndStimulus,
            0.35,
            101,
        )
        .unwrap();
        assert!(split.train_rater_ids.iter().all(|id| !split.test_rater_ids.contains(id)));
        assert!(split
            .train_stimulus_group_ids
            .iter()
            .all(|id| !split.test_stimulus_group_ids.contains(id)));
        assert!(!split.excluded_indices.is_empty());
        assert_eq!(
            ratings.len(),
            split.train_indices.len() + split.test_indices.len() + split.excluded_indices.len()
        );
    }

    #[test]
    fn grouped_split_rejects_mismatched_groups_duplicate_rows_and_bad_fraction() {
        let ratings = vec![rating("item", "rater", 0), rating("item", "rater", 1)];
        let groups = vec!["family".to_owned(), "family".to_owned()];
        assert!(matches!(
            build_ordinal_grouped_split(
                &ratings,
                &groups,
                OrdinalSplitStrategy::ParticipantHeldOut,
                0.5,
                1
            ),
            Err(OrdinalSplitError::DuplicateRaterItem { .. })
        ));
        assert!(matches!(
            build_ordinal_grouped_split(
                &ratings[..1],
                &groups,
                OrdinalSplitStrategy::ParticipantHeldOut,
                0.5,
                1
            ),
            Err(OrdinalSplitError::GroupCountMismatch { .. })
        ));

        let inconsistent_groups = vec!["family-a".to_owned(), "family-b".to_owned()];
        let same_item_different_group = vec![
            rating("same-item", "r1", 0),
            rating("same-item", "r2", 1),
        ];
        assert!(matches!(
            build_ordinal_grouped_split(
                &same_item_different_group,
                &inconsistent_groups,
                OrdinalSplitStrategy::StimulusGroupHeldOut,
                0.5,
                1
            ),
            Err(OrdinalSplitError::InconsistentStimulusGrouping { .. })
        ));
        assert!(matches!(
            build_ordinal_grouped_split(
                &ratings[..1],
                &groups[..1],
                OrdinalSplitStrategy::ParticipantHeldOut,
                1.0,
                1
            ),
            Err(OrdinalSplitError::InvalidHoldoutFraction(_))
        ));
    }

    #[test]
    fn csv_adapter_preserves_rows_and_explicitly_converts_one_based_ratings() {
        let csv = "item_id,rater_id,rating\npoem-a,r1,1\npoem-a,r2,5\npoem-b,r1,3\n";
        let ratings =
            parse_ordinal_ratings_csv(csv.as_bytes(), &csv_columns(1), 5).unwrap();
        assert_eq!(ratings.len(), 3);
        assert_eq!(ratings[0], rating("poem-a", "r1", 0));
        assert_eq!(ratings[1], rating("poem-a", "r2", 4));
        assert_eq!(ratings[2], rating("poem-b", "r1", 2));
    }

    #[test]
    fn csv_adapter_supports_zero_based_ratings_without_guessing() {
        let csv = "item_id,rater_id,rating\nimage-a,user-1,0\nimage-b,user-1,4\n";
        let ratings =
            parse_ordinal_ratings_csv(csv.as_bytes(), &csv_columns(0), 5).unwrap();
        assert_eq!(ratings[0].category, 0);
        assert_eq!(ratings[1].category, 4);
    }

    #[test]
    fn csv_adapter_rejects_missing_columns_and_duplicate_keys() {
        let missing = "item_id,rating\nimage-a,3\n";
        assert!(matches!(
            parse_ordinal_ratings_csv(missing.as_bytes(), &csv_columns(1), 5),
            Err(OrdinalScoringError::MissingCsvColumn { .. })
        ));

        let duplicate = "item_id,rater_id,rating\nimage-a,user-1,3\nimage-a,user-1,4\n";
        assert!(matches!(
            parse_ordinal_ratings_csv(duplicate.as_bytes(), &csv_columns(1), 5),
            Err(OrdinalScoringError::DuplicateRating { .. })
        ));
    }

    #[test]
    fn csv_adapter_rejects_empty_malformed_and_out_of_range_values() {
        let empty = "item_id,rater_id,rating\nimage-a,,3\n";
        assert!(matches!(
            parse_ordinal_ratings_csv(empty.as_bytes(), &csv_columns(1), 5),
            Err(OrdinalScoringError::EmptyCsvField { .. })
        ));

        let malformed = "item_id,rater_id,rating\nimage-a,user-1,three\n";
        assert!(matches!(
            parse_ordinal_ratings_csv(malformed.as_bytes(), &csv_columns(1), 5),
            Err(OrdinalScoringError::InvalidCsvInteger { .. })
        ));

        let out_of_range = "item_id,rater_id,rating\nimage-a,user-1,6\n";
        assert!(matches!(
            parse_ordinal_ratings_csv(out_of_range.as_bytes(), &csv_columns(1), 5),
            Err(OrdinalScoringError::CsvRatingOutOfRange { .. })
        ));
    }

    #[test]
    fn csv_adapter_rejects_ambiguous_column_selection_and_empty_files() {
        let duplicate_columns = OrdinalCsvColumns {
            item_id: "id".to_owned(),
            rater_id: "id".to_owned(),
            rating: "rating".to_owned(),
            rating_offset: 0,
        };
        let csv = "id,rating\nx,3\n";
        assert!(matches!(
            parse_ordinal_ratings_csv(csv.as_bytes(), &duplicate_columns, 5),
            Err(OrdinalScoringError::DuplicateCsvColumnSelection)
        ));

        let empty = "item_id,rater_id,rating\n";
        assert!(matches!(
            parse_ordinal_ratings_csv(empty.as_bytes(), &csv_columns(1), 5),
            Err(OrdinalScoringError::EmptyRatings)
        ));
    }

    #[test]
    fn population_scorer_preserves_bimodal_preferences() {
        let ratings = vec![
            rating("landscape", "r1", 0),
            rating("landscape", "r2", 0),
            rating("landscape", "r3", 4),
            rating("landscape", "r4", 4),
        ];
        let predictions = vec![PopulationOrdinalPrediction {
            item_id: "landscape".to_owned(),
            probabilities: vec![0.5, 0.0, 0.0, 0.0, 0.5],
        }];

        let metrics = score_population_ordinal(&ratings, &predictions, 5).unwrap();
        assert_eq!(metrics.items, 1);
        assert_eq!(metrics.raters, 4);
        assert_eq!(metrics.ratings, 4);
        assert!(metrics.mean_item_earth_mover_distance.abs() < 1e-12);
        assert!(metrics.modal_accuracy <= 0.5);
    }

    #[test]
    fn personalized_scorer_requires_rater_item_predictions() {
        let ratings = vec![rating("poem", "r1", 0), rating("poem", "r2", 4)];
        let predictions = vec![
            PersonalizedOrdinalPrediction {
                item_id: "poem".to_owned(),
                rater_id: "r1".to_owned(),
                probabilities: vec![0.9, 0.025, 0.025, 0.025, 0.025],
            },
            PersonalizedOrdinalPrediction {
                item_id: "poem".to_owned(),
                rater_id: "r2".to_owned(),
                probabilities: vec![0.025, 0.025, 0.025, 0.025, 0.9],
            },
        ];

        let metrics = score_personalized_ordinal(&ratings, &predictions, 5).unwrap();
        assert_eq!(metrics.ratings, 2);
        assert_eq!(metrics.raters, 2);
        assert_eq!(metrics.modal_accuracy, 1.0);
        assert!(metrics.log_loss < 0.11);
    }

    #[test]
    fn rejects_probability_mass_that_does_not_sum_to_one() {
        let ratings = vec![rating("item", "r1", 0)];
        let predictions = vec![PopulationOrdinalPrediction {
            item_id: "item".to_owned(),
            probabilities: vec![0.2, 0.2, 0.2, 0.2, 0.1],
        }];

        let error = score_population_ordinal(&ratings, &predictions, 5).unwrap_err();
        assert!(matches!(
            error,
            OrdinalScoringError::ProbabilityMassMismatch { .. }
        ));
    }

    #[test]
    fn rejects_missing_personalized_predictions() {
        let ratings = vec![rating("item", "r1", 0)];
        let predictions = vec![PersonalizedOrdinalPrediction {
            item_id: "different-item".to_owned(),
            rater_id: "r1".to_owned(),
            probabilities: vec![0.2, 0.2, 0.2, 0.2, 0.2],
        }];
        let error = score_personalized_ordinal(&ratings, &predictions, 5).unwrap_err();
        assert!(matches!(
            error,
            OrdinalScoringError::MissingPersonalizedPrediction { .. }
        ));
    }

    #[test]
    fn rejects_duplicate_human_rater_item_records() {
        let ratings = vec![rating("item", "r1", 0), rating("item", "r1", 1)];
        let predictions = vec![PopulationOrdinalPrediction {
            item_id: "item".to_owned(),
            probabilities: vec![0.5, 0.5],
        }];

        let error = score_population_ordinal(&ratings, &predictions, 2).unwrap_err();
        assert!(matches!(error, OrdinalScoringError::DuplicateRating { .. }));
    }
}
