// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
//! Pairwise preference evaluation and cost-aware active-query selection.
//!
//! This module keeps population preferences separate from known-user
//! personalization and provides acquisition baselines for active preference
//! studies. The Fisher/D-optimal selector is a local logistic/Laplace
//! approximation, not exact Bayesian expected information gain. It requires a
//! covariance estimate for the latent preference parameters.
//!
//! The input feature vector is the difference between the feature profiles of
//! item A and item B. For a Bradley-Terry/logistic model, the local Fisher
//! information contribution is p(1-p) * x*x^T. The rank-one determinant lemma
//! gives the D-optimal log-volume gain 0.5*ln(1 + p(1-p)*x^T*Sigma*x).
//!
//! Human choice rows are scored individually. Query-macro metrics are also
//! returned so heavily annotated pairs do not silently dominate the summary.
//! Confidence intervals must be clustered by rater and query/item pair.

use std::collections::{HashMap, HashSet};
use std::fmt;

use symthaea_aesthetic::{
    AestheticScore,
    novelty::{PreferenceSource, TasteModel},
};

/// One observed two-alternative preference response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PairwiseChoice {
    /// The rater preferred item A.
    A,
    /// The rater preferred item B.
    B,
}

/// One human judgement for a specific comparison and rater.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PairwiseRating {
    pub query_id: String,
    pub rater_id: String,
    pub choice: PairwiseChoice,
}

/// Laplace-smoothed five-class response-prevalence baseline.
///
/// Fit this only on the training partition. It deliberately ignores item
/// features, listener identity and context, providing a transparent prevalence
/// baseline that learned preference models must beat on held-out data.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultiwayClassPrior {
    pub counts: [usize; 5],
    pub smoothing: f64,
    pub probabilities: [f64; 5],
}

#[derive(Debug, Clone, PartialEq)]
pub enum MultiwayPriorError {
    EmptyTrainingRatings,
    InvalidSmoothing(f64),
    EmptyQueryId,
    EmptyRatingIdentifier { field: &'static str, index: usize },
    DuplicateTrainingRating { query_id: String, rater_id: String },
}

impl fmt::Display for MultiwayPriorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyTrainingRatings => {
                write!(f, "class-prior fitting requires training ratings")
            }
            Self::InvalidSmoothing(value) => write!(
                f,
                "Laplace smoothing must be finite and positive, got {value}"
            ),
            Self::EmptyQueryId => write!(f, "class-prior prediction query ID must not be empty"),
            Self::EmptyRatingIdentifier { field, index } => {
                write!(
                    f,
                    "class-prior training {field} at row {index} must not be empty"
                )
            }
            Self::DuplicateTrainingRating { query_id, rater_id } => {
                write!(
                    f,
                    "duplicate class-prior training response for query {query_id} by rater {rater_id}"
                )
            }
        }
    }
}

impl std::error::Error for MultiwayPriorError {}

/// Fit a fixed five-way class-prevalence baseline from training annotations.
pub fn fit_multiway_class_prior(
    training_ratings: &[MultiwayPairwiseRating],
    smoothing: f64,
) -> Result<MultiwayClassPrior, MultiwayPriorError> {
    if training_ratings.is_empty() {
        return Err(MultiwayPriorError::EmptyTrainingRatings);
    }
    if !smoothing.is_finite() || smoothing <= 0.0 {
        return Err(MultiwayPriorError::InvalidSmoothing(smoothing));
    }
    let mut counts = [0usize; 5];
    let mut seen = HashSet::new();
    for (index, rating) in training_ratings.iter().enumerate() {
        if rating.query_id.trim().is_empty() {
            return Err(MultiwayPriorError::EmptyRatingIdentifier {
                field: "query_id",
                index,
            });
        }
        if rating.rater_id.trim().is_empty() {
            return Err(MultiwayPriorError::EmptyRatingIdentifier {
                field: "rater_id",
                index,
            });
        }
        if !seen.insert((rating.query_id.clone(), rating.rater_id.clone())) {
            return Err(MultiwayPriorError::DuplicateTrainingRating {
                query_id: rating.query_id.clone(),
                rater_id: rating.rater_id.clone(),
            });
        }
        counts[rating.response.index()] += 1;
    }
    let denominator = training_ratings.len() as f64 + 5.0 * smoothing;
    let probabilities =
        std::array::from_fn(|index| (counts[index] as f64 + smoothing) / denominator);
    Ok(MultiwayClassPrior {
        counts,
        smoothing,
        probabilities,
    })
}

impl MultiwayClassPrior {
    /// Predict the same training-prevalence distribution for any unseen query.
    pub fn predict(
        &self,
        query_id: &str,
    ) -> Result<PopulationMultiwayPrediction, MultiwayPriorError> {
        if query_id.trim().is_empty() {
            return Err(MultiwayPriorError::EmptyQueryId);
        }
        Ok(PopulationMultiwayPrediction {
            query_id: query_id.to_owned(),
            probabilities: self.probabilities,
        })
    }

    /// Build the exact query coverage required by the population scorer.
    pub fn predict_for_queries<'a>(
        &self,
        query_ids: impl IntoIterator<Item = &'a str>,
    ) -> Result<Vec<PopulationMultiwayPrediction>, MultiwayPriorError> {
        query_ids
            .into_iter()
            .map(|query_id| self.predict(query_id))
            .collect()
    }
}

/// Human response classes for preference comparisons where forcing A/B
/// would erase legitimate ties, neither-option judgments or missing context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultiwayPairwiseResponse {
    PreferA,
    PreferB,
    Tie,
    Neither,
    InsufficientContext,
}

impl MultiwayPairwiseResponse {
    fn index(self) -> usize {
        match self {
            Self::PreferA => 0,
            Self::PreferB => 1,
            Self::Tie => 2,
            Self::Neither => 3,
            Self::InsufficientContext => 4,
        }
    }
}

/// One multi-outcome human response for a comparison and rater.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiwayPairwiseRating {
    pub query_id: String,
    pub rater_id: String,
    pub response: MultiwayPairwiseResponse,
}

/// Predicted distribution over A, B, tie, neither and insufficient context.
#[derive(Debug, Clone, PartialEq)]
pub struct PopulationMultiwayPrediction {
    pub query_id: String,
    pub probabilities: [f64; 5],
}

/// Known-user multiway prediction for an exact rater/comparison pair.
#[derive(Debug, Clone, PartialEq)]
pub struct PersonalizedMultiwayPrediction {
    pub query_id: String,
    pub rater_id: String,
    pub probabilities: [f64; 5],
}

/// Multiway proper scores, both row-weighted and query-macro averaged.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultiwayPairwiseMetrics {
    pub queries: usize,
    pub raters: usize,
    pub responses: usize,
    pub brier_score: f64,
    pub log_loss: f64,
    /// Micro accuracy, which remains sensitive to response prevalence.
    pub accuracy: f64,
    /// Mean recall over response classes present in the evaluation sample.
    pub class_balanced_accuracy: Option<f64>,
    /// Ten-bin one-vs-rest expected calibration error for each response class.
    pub classwise_ece_10_bin: [f64; 5],
    /// Unweighted mean of the five classwise ECE values; secondary diagnostic.
    pub mean_classwise_ece_10_bin: f64,
    pub query_macro_brier_score: f64,
    pub query_macro_log_loss: f64,
    pub query_macro_accuracy: f64,
    pub response_counts: [usize; 5],
    /// Rows are observed classes; columns are predicted classes.
    pub confusion_matrix: [[usize; 5]; 5],
}

/// Training hyperparameters for the symmetry-constrained five-outcome model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultiwayPreferenceConfig {
    pub learning_rate: f64,
    pub l2: f64,
}

impl Default for MultiwayPreferenceConfig {
    fn default() -> Self {
        Self {
            learning_rate: 0.05,
            l2: 1e-3,
        }
    }
}

/// A symmetry-constrained multinomial preference learner.
///
/// Its five logits correspond to Prefer A, Prefer B, Tie, Neither, and
/// Insufficient Context. Swapping A/B negates the signed-difference feature
/// vector while preserving absolute differences, pair means and context
/// completeness. Consequently the A/B probabilities swap exactly and the
/// other three probabilities remain exactly invariant, independent of
/// training data or parameter values.
///
/// This is a point-prediction learner. Probabilities are not considered
/// calibrated until evaluated on held-out human responses.
#[derive(Debug, Clone)]
pub struct MultiwayPreferenceModel {
    win_difference_weights: [f64; 4],
    win_symmetric_weights: [f64; 9],
    tie_weights: [f64; 9],
    neither_weights: [f64; 9],
    insufficient_context_weights: [f64; 9],
    win_bias: f64,
    tie_bias: f64,
    neither_bias: f64,
    insufficient_context_bias: f64,
    config: MultiwayPreferenceConfig,
    examples_seen: usize,
    source_counts: [usize; 4],
}

/// Input and configuration errors for the symmetric multiway model.
#[derive(Debug, Clone, PartialEq)]
pub enum MultiwayModelError {
    InvalidLearningRate(f64),
    InvalidL2(f64),
    InvalidConfidence(f64),
    InvalidContextCompleteness(f64),
    EmptyQueryId,
    EmptyRaterId,
    InvalidAestheticScore(TasteModelAdapterError),
}

impl fmt::Display for MultiwayModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLearningRate(value) => {
                write!(
                    f,
                    "multiway learning rate must be finite and positive, got {value}"
                )
            }
            Self::InvalidL2(value) => {
                write!(
                    f,
                    "multiway L2 strength must be finite and non-negative, got {value}"
                )
            }
            Self::InvalidConfidence(value) => {
                write!(
                    f,
                    "multiway confidence must be finite and in [0, 1], got {value}"
                )
            }
            Self::InvalidContextCompleteness(value) => write!(
                f,
                "context completeness must be finite and in [0, 1], got {value}"
            ),
            Self::EmptyQueryId => write!(f, "multiway query ID must not be empty"),
            Self::EmptyRaterId => write!(f, "multiway rater ID must not be empty"),
            Self::InvalidAestheticScore(error) => {
                write!(f, "invalid aesthetic input for multiway model: {error}")
            }
        }
    }
}

impl std::error::Error for MultiwayModelError {}

#[derive(Debug, Clone, Copy)]
struct MultiwayPairFeatures {
    difference: [f64; 4],
    symmetric: [f64; 9],
}

impl MultiwayPreferenceModel {
    pub fn new(config: MultiwayPreferenceConfig) -> Result<Self, MultiwayModelError> {
        if !config.learning_rate.is_finite() || config.learning_rate <= 0.0 {
            return Err(MultiwayModelError::InvalidLearningRate(
                config.learning_rate,
            ));
        }
        if !config.l2.is_finite() || config.l2 < 0.0 {
            return Err(MultiwayModelError::InvalidL2(config.l2));
        }
        Ok(Self {
            win_difference_weights: [0.0; 4],
            win_symmetric_weights: [0.0; 9],
            tie_weights: [0.0; 9],
            neither_weights: [0.0; 9],
            insufficient_context_weights: [0.0; 9],
            win_bias: 0.0,
            tie_bias: 0.0,
            neither_bias: 0.0,
            insufficient_context_bias: 0.0,
            config,
            examples_seen: 0,
            source_counts: [0; 4],
        })
    }

    /// Train from one explicit human/population/analyst/self-critic outcome.
    ///
    /// Confidence is a reliability weight, not a probability that the response
    /// is correct. A value of zero records provenance but produces no update.
    pub fn train_pairwise(
        &mut self,
        item_a: &AestheticScore,
        item_b: &AestheticScore,
        response: MultiwayPairwiseResponse,
        context_completeness: f64,
        confidence: f64,
        source: PreferenceSource,
    ) -> Result<(), MultiwayModelError> {
        if !confidence.is_finite() || !(0.0..=1.0).contains(&confidence) {
            return Err(MultiwayModelError::InvalidConfidence(confidence));
        }
        let features = multiway_pair_features(item_a, item_b, context_completeness)?;
        let probabilities = self.probabilities_for_features(&features);
        let mut delta = probabilities;
        delta[response.index()] -= 1.0;

        let directional_delta = delta[0] - delta[1];
        let shared_win_delta = delta[0] + delta[1];
        let step = self.config.learning_rate * confidence;
        for index in 0..4 {
            self.win_difference_weights[index] -= step
                * (directional_delta * features.difference[index]
                    + self.config.l2 * self.win_difference_weights[index]);
        }
        for index in 0..9 {
            self.win_symmetric_weights[index] -= step
                * (shared_win_delta * features.symmetric[index]
                    + self.config.l2 * self.win_symmetric_weights[index]);
            self.tie_weights[index] -= step
                * (delta[2] * features.symmetric[index] + self.config.l2 * self.tie_weights[index]);
            self.neither_weights[index] -= step
                * (delta[3] * features.symmetric[index]
                    + self.config.l2 * self.neither_weights[index]);
            self.insufficient_context_weights[index] -= step
                * (delta[4] * features.symmetric[index]
                    + self.config.l2 * self.insufficient_context_weights[index]);
        }
        self.win_bias -= step * shared_win_delta;
        self.tie_bias -= step * delta[2];
        self.neither_bias -= step * delta[3];
        self.insufficient_context_bias -= step * delta[4];
        self.clamp_parameters();

        self.examples_seen = self.examples_seen.saturating_add(1);
        let source_index = multiway_source_index(source);
        self.source_counts[source_index] = self.source_counts[source_index].saturating_add(1);
        Ok(())
    }

    /// Predict the five-outcome response distribution for one comparison.
    pub fn predict(
        &self,
        query_id: &str,
        item_a: &AestheticScore,
        item_b: &AestheticScore,
        context_completeness: f64,
    ) -> Result<PopulationMultiwayPrediction, MultiwayModelError> {
        if query_id.trim().is_empty() {
            return Err(MultiwayModelError::EmptyQueryId);
        }
        let features = multiway_pair_features(item_a, item_b, context_completeness)?;
        Ok(PopulationMultiwayPrediction {
            query_id: query_id.to_owned(),
            probabilities: self.probabilities_for_features(&features),
        })
    }

    /// Predict a known participant's response using their separately trained
    /// model instance. No user identity is inferred by this learner.
    pub fn predict_for_rater(
        &self,
        query_id: &str,
        rater_id: &str,
        item_a: &AestheticScore,
        item_b: &AestheticScore,
        context_completeness: f64,
    ) -> Result<PersonalizedMultiwayPrediction, MultiwayModelError> {
        if rater_id.trim().is_empty() {
            return Err(MultiwayModelError::EmptyRaterId);
        }
        let prediction = self.predict(query_id, item_a, item_b, context_completeness)?;
        Ok(PersonalizedMultiwayPrediction {
            query_id: prediction.query_id,
            rater_id: rater_id.to_owned(),
            probabilities: prediction.probabilities,
        })
    }

    pub fn examples_seen(&self) -> usize {
        self.examples_seen
    }

    pub fn source_count(&self, source: PreferenceSource) -> usize {
        self.source_counts[multiway_source_index(source)]
    }

    fn probabilities_for_features(&self, features: &MultiwayPairFeatures) -> [f64; 5] {
        let shared_win = self.win_bias + dot(&self.win_symmetric_weights, &features.symmetric);
        let directional = dot(&self.win_difference_weights, &features.difference);
        let logits = [
            shared_win + directional,
            shared_win - directional,
            self.tie_bias + dot(&self.tie_weights, &features.symmetric),
            self.neither_bias + dot(&self.neither_weights, &features.symmetric),
            self.insufficient_context_bias
                + dot(&self.insufficient_context_weights, &features.symmetric),
        ];
        stable_softmax(logits)
    }

    fn clamp_parameters(&mut self) {
        for weight in &mut self.win_difference_weights {
            *weight = weight.clamp(-12.0, 12.0);
        }
        for weights in [
            &mut self.win_symmetric_weights,
            &mut self.tie_weights,
            &mut self.neither_weights,
            &mut self.insufficient_context_weights,
        ] {
            for weight in weights {
                *weight = weight.clamp(-12.0, 12.0);
            }
        }
        self.win_bias = self.win_bias.clamp(-12.0, 12.0);
        self.tie_bias = self.tie_bias.clamp(-12.0, 12.0);
        self.neither_bias = self.neither_bias.clamp(-12.0, 12.0);
        self.insufficient_context_bias = self.insufficient_context_bias.clamp(-12.0, 12.0);
    }
}

fn multiway_pair_features(
    item_a: &AestheticScore,
    item_b: &AestheticScore,
    context_completeness: f64,
) -> Result<MultiwayPairFeatures, MultiwayModelError> {
    validate_aesthetic_score(item_a, "item A")
        .map_err(MultiwayModelError::InvalidAestheticScore)?;
    validate_aesthetic_score(item_b, "item B")
        .map_err(MultiwayModelError::InvalidAestheticScore)?;
    if !context_completeness.is_finite() || !(0.0..=1.0).contains(&context_completeness) {
        return Err(MultiwayModelError::InvalidContextCompleteness(
            context_completeness,
        ));
    }

    let a = [
        f64::from(item_a.order),
        f64::from(item_a.complexity),
        f64::from(item_a.harmony),
        f64::from(item_a.birkhoff),
    ];
    let b = [
        f64::from(item_b.order),
        f64::from(item_b.complexity),
        f64::from(item_b.harmony),
        f64::from(item_b.birkhoff),
    ];
    let difference: [f64; 4] = std::array::from_fn(|index| a[index] - b[index]);
    let absolute_difference: [f64; 4] = std::array::from_fn(|index| difference[index].abs());
    let mean: [f64; 4] = std::array::from_fn(|index| 0.5 * (a[index] + b[index]));
    let symmetric = [
        absolute_difference[0],
        absolute_difference[1],
        absolute_difference[2],
        absolute_difference[3],
        mean[0],
        mean[1],
        mean[2],
        mean[3],
        context_completeness,
    ];
    Ok(MultiwayPairFeatures {
        difference,
        symmetric,
    })
}

fn dot<const N: usize>(weights: &[f64; N], features: &[f64; N]) -> f64 {
    weights
        .iter()
        .zip(features.iter())
        .map(|(weight, feature)| weight * feature)
        .sum()
}

fn stable_softmax(logits: [f64; 5]) -> [f64; 5] {
    let max_logit = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut probabilities = logits.map(|logit| (logit - max_logit).exp());
    let total = probabilities.iter().sum::<f64>();
    for probability in &mut probabilities {
        *probability /= total;
    }
    probabilities
}

/// One candidate comparison for five-outcome active preference elicitation.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiwayPreferenceQueryCandidate {
    pub query_id: String,
    pub item_a_id: String,
    pub item_b_id: String,
    pub item_a: AestheticScore,
    pub item_b: AestheticScore,
    pub context_completeness: f64,
    pub cost_units: f64,
}

/// Initial five-outcome acquisition baselines.
///
/// PredictiveEntropyPerCost ranks questions by normalized entropy of the
/// five-outcome response distribution divided by declared interaction cost.
/// Random is a deterministic content-independent comparator. This is not
/// parameter expected information gain: it does not integrate over a posterior
/// or model how the answer changes parameter uncertainty.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultiwayAcquisitionStrategy {
    PredictiveEntropyPerCost,
    Random { seed: u64 },
}

/// Interaction-count and interaction-cost limits for multiway acquisition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultiwayAcquisitionBudget {
    pub max_queries: usize,
    pub max_cost_units: f64,
}

/// Selected multiway comparison, including the model's response uncertainty.
#[derive(Debug, Clone, PartialEq)]
pub struct SelectedMultiwayPreferenceQuery {
    pub rank: usize,
    pub query_id: String,
    pub item_a_id: String,
    pub item_b_id: String,
    pub response_probabilities: [f64; 5],
    pub response_entropy_nats: f64,
    pub selection_score: f64,
    pub cost_units: f64,
}

/// Multiway query selection trace with explicit budget accounting.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiwayAcquisitionResult {
    pub strategy: MultiwayAcquisitionStrategy,
    pub selected: Vec<SelectedMultiwayPreferenceQuery>,
    pub queries_considered: usize,
    pub total_cost_units: f64,
    pub remaining_cost_units: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum MultiwayAcquisitionError {
    InvalidBudget,
    EmptyQueryId { index: usize },
    EmptyItemId { index: usize },
    SameItem { query_id: String },
    DuplicateQueryId { query_id: String },
    InvalidCost { query_id: String, cost_units: f64 },
    Model(MultiwayModelError),
}

impl fmt::Display for MultiwayAcquisitionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBudget => write!(
                f,
                "multiway query budget must have positive count and finite positive cost"
            ),
            Self::EmptyQueryId { index } => {
                write!(f, "multiway candidate query ID at index {index} is empty")
            }
            Self::EmptyItemId { index } => {
                write!(f, "multiway candidate item ID at index {index} is empty")
            }
            Self::SameItem { query_id } => {
                write!(f, "multiway query {query_id} compares an item with itself")
            }
            Self::DuplicateQueryId { query_id } => {
                write!(f, "duplicate multiway query ID {query_id}")
            }
            Self::InvalidCost {
                query_id,
                cost_units,
            } => {
                write!(f, "multiway query {query_id} has invalid cost {cost_units}")
            }
            Self::Model(error) => write!(f, "multiway query prediction failed: {error}"),
        }
    }
}

impl std::error::Error for MultiwayAcquisitionError {}

impl From<MultiwayModelError> for MultiwayAcquisitionError {
    fn from(value: MultiwayModelError) -> Self {
        Self::Model(value)
    }
}

/// Greedily select five-outcome comparisons under count and interaction-cost
/// budgets. Predictive entropy is normalized by ln(5), then divided by cost.
/// Candidate answers are not needed for selection and never enter this API.
///
/// This is a static batch baseline: for a sequential human interaction loop,
/// collect one response, update/refit the model, then call the selector again.
pub fn select_multiway_preference_queries(
    model: &MultiwayPreferenceModel,
    candidates: &[MultiwayPreferenceQueryCandidate],
    budget: MultiwayAcquisitionBudget,
    strategy: MultiwayAcquisitionStrategy,
) -> Result<MultiwayAcquisitionResult, MultiwayAcquisitionError> {
    if budget.max_queries == 0 || !budget.max_cost_units.is_finite() || budget.max_cost_units <= 0.0
    {
        return Err(MultiwayAcquisitionError::InvalidBudget);
    }

    let mut seen = HashSet::new();
    let mut ranked = Vec::with_capacity(candidates.len());
    for (index, candidate) in candidates.iter().enumerate() {
        if candidate.query_id.trim().is_empty() {
            return Err(MultiwayAcquisitionError::EmptyQueryId { index });
        }
        if candidate.item_a_id.trim().is_empty() || candidate.item_b_id.trim().is_empty() {
            return Err(MultiwayAcquisitionError::EmptyItemId { index });
        }
        if candidate.item_a_id == candidate.item_b_id {
            return Err(MultiwayAcquisitionError::SameItem {
                query_id: candidate.query_id.clone(),
            });
        }
        if !candidate.cost_units.is_finite() || candidate.cost_units <= 0.0 {
            return Err(MultiwayAcquisitionError::InvalidCost {
                query_id: candidate.query_id.clone(),
                cost_units: candidate.cost_units,
            });
        }
        if !seen.insert(candidate.query_id.clone()) {
            return Err(MultiwayAcquisitionError::DuplicateQueryId {
                query_id: candidate.query_id.clone(),
            });
        }

        let prediction = model.predict(
            &candidate.query_id,
            &candidate.item_a,
            &candidate.item_b,
            candidate.context_completeness,
        )?;
        let entropy = categorical_entropy(&prediction.probabilities);
        let normalized_entropy = entropy / 5.0_f64.ln();
        let score = match strategy {
            MultiwayAcquisitionStrategy::PredictiveEntropyPerCost => {
                normalized_entropy / candidate.cost_units
            }
            MultiwayAcquisitionStrategy::Random { .. } => 0.0,
        };
        let random_key = match strategy {
            MultiwayAcquisitionStrategy::Random { seed } => {
                splitmix64(seed ^ stable_hash(&candidate.query_id))
            }
            MultiwayAcquisitionStrategy::PredictiveEntropyPerCost => 0,
        };
        ranked.push((index, prediction.probabilities, entropy, score, random_key));
    }

    ranked.sort_by(|left, right| {
        if matches!(strategy, MultiwayAcquisitionStrategy::Random { .. }) {
            return left.4.cmp(&right.4).then_with(|| {
                candidates[left.0]
                    .query_id
                    .cmp(&candidates[right.0].query_id)
            });
        }
        right.3.total_cmp(&left.3).then_with(|| {
            candidates[left.0]
                .query_id
                .cmp(&candidates[right.0].query_id)
        })
    });

    let mut selected = Vec::new();
    let mut total_cost = 0.0;
    for (index, probabilities, entropy, score, _) in ranked {
        if selected.len() >= budget.max_queries {
            break;
        }
        let candidate = &candidates[index];
        if total_cost + candidate.cost_units > budget.max_cost_units + 1e-12 {
            continue;
        }
        total_cost += candidate.cost_units;
        selected.push(SelectedMultiwayPreferenceQuery {
            rank: selected.len() + 1,
            query_id: candidate.query_id.clone(),
            item_a_id: candidate.item_a_id.clone(),
            item_b_id: candidate.item_b_id.clone(),
            response_probabilities: probabilities,
            response_entropy_nats: entropy,
            selection_score: score,
            cost_units: candidate.cost_units,
        });
    }

    Ok(MultiwayAcquisitionResult {
        strategy,
        selected,
        queries_considered: candidates.len(),
        total_cost_units: total_cost,
        remaining_cost_units: (budget.max_cost_units - total_cost).max(0.0),
    })
}

/// Evaluator-side candidate response for sequential five-outcome personalization.
/// The observed response is not copied into the acquisition candidate passed
/// to the selector; it is read only after the question has been selected.
#[derive(Debug, Clone, PartialEq)]
pub struct ActiveMultiwayPreferenceCandidate {
    pub query_id: String,
    pub item_a_id: String,
    pub item_b_id: String,
    pub item_a: AestheticScore,
    pub item_b: AestheticScore,
    pub context_completeness: f64,
    pub observed_response: MultiwayPairwiseResponse,
    pub confidence: f64,
    pub cost_units: f64,
}

/// One disjoint held-out pair for evaluating a target user after every query.
#[derive(Debug, Clone, PartialEq)]
pub struct ActiveMultiwayPreferenceHeldOutPair {
    pub query_id: String,
    pub item_a_id: String,
    pub item_b_id: String,
    pub item_a: AestheticScore,
    pub item_b: AestheticScore,
    pub context_completeness: f64,
    pub observed_response: MultiwayPairwiseResponse,
}

/// Sequential multiway elicitation limits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActiveMultiwayPreferenceSessionConfig {
    pub max_queries: usize,
    pub max_cost_units: f64,
}

/// Held-out metrics after a given number of elicited comparisons.
#[derive(Debug, Clone, PartialEq)]
pub struct ActiveMultiwayPreferenceCheckpoint {
    pub queries_asked: usize,
    pub cost_used: f64,
    pub held_out_metrics: MultiwayPairwiseMetrics,
}

/// Sequential replay result. The initial model is cloned and remains unmodified.
#[derive(Debug, Clone, PartialEq)]
pub struct ActiveMultiwayPreferenceSessionResult {
    pub strategy: MultiwayAcquisitionStrategy,
    pub selected_queries: Vec<SelectedMultiwayPreferenceQuery>,
    /// Includes a zero-query baseline checkpoint.
    pub checkpoints: Vec<ActiveMultiwayPreferenceCheckpoint>,
    pub total_cost_units: f64,
    pub remaining_cost_units: f64,
    pub final_examples_seen: usize,
}

/// Fail-closed errors for the sequential five-outcome replay.
#[derive(Debug, Clone, PartialEq)]
pub enum ActiveMultiwayPreferenceSessionError {
    EmptyRaterId,
    EmptyCandidates,
    EmptyHeldOut,
    InvalidBudget,
    EmptyQueryId {
        query_id: String,
    },
    EmptyItemId {
        query_id: String,
    },
    SameItem {
        query_id: String,
    },
    DuplicateQueryId {
        query_id: String,
    },
    DuplicateComparisonPair {
        item_a_id: String,
        item_b_id: String,
    },
    CandidateHeldOutQueryOverlap {
        query_id: String,
    },
    CandidateHeldOutPairOverlap {
        item_a_id: String,
        item_b_id: String,
    },
    InvalidConfidence {
        query_id: String,
        confidence: f64,
    },
    InvalidCost {
        query_id: String,
        cost_units: f64,
    },
    Model(MultiwayModelError),
    Acquisition(MultiwayAcquisitionError),
    Scoring(MultiwayScoringError),
}

impl fmt::Display for ActiveMultiwayPreferenceSessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyRaterId => write!(f, "target rater ID must not be empty"),
            Self::EmptyCandidates => {
                write!(f, "at least one active multiway candidate is required")
            }
            Self::EmptyHeldOut => {
                write!(f, "at least one multiway held-out comparison is required")
            }
            Self::InvalidBudget => {
                write!(f, "active multiway preference session budget is invalid")
            }
            Self::EmptyQueryId { query_id } => write!(f, "empty query ID: {query_id}"),
            Self::EmptyItemId { query_id } => write!(f, "query {query_id} has an empty item ID"),
            Self::SameItem { query_id } => {
                write!(f, "query {query_id} compares an item with itself")
            }
            Self::DuplicateQueryId { query_id } => write!(f, "duplicate query ID {query_id}"),
            Self::DuplicateComparisonPair {
                item_a_id,
                item_b_id,
            } => {
                write!(
                    f,
                    "comparison pair {item_a_id}/{item_b_id} occurs more than once"
                )
            }
            Self::CandidateHeldOutQueryOverlap { query_id } => {
                write!(
                    f,
                    "query {query_id} occurs in both acquisition and held-out sets"
                )
            }
            Self::CandidateHeldOutPairOverlap {
                item_a_id,
                item_b_id,
            } => {
                write!(
                    f,
                    "comparison pair {item_a_id}/{item_b_id} occurs in both acquisition and held-out sets"
                )
            }
            Self::InvalidConfidence {
                query_id,
                confidence,
            } => {
                write!(f, "query {query_id} has invalid confidence {confidence}")
            }
            Self::InvalidCost {
                query_id,
                cost_units,
            } => {
                write!(
                    f,
                    "query {query_id} has invalid interaction cost {cost_units}"
                )
            }
            Self::Model(error) => write!(f, "multiway model failed: {error}"),
            Self::Acquisition(error) => write!(f, "multiway acquisition failed: {error}"),
            Self::Scoring(error) => write!(f, "multiway held-out scoring failed: {error}"),
        }
    }
}

impl std::error::Error for ActiveMultiwayPreferenceSessionError {}

impl From<MultiwayModelError> for ActiveMultiwayPreferenceSessionError {
    fn from(value: MultiwayModelError) -> Self {
        Self::Model(value)
    }
}

impl From<MultiwayAcquisitionError> for ActiveMultiwayPreferenceSessionError {
    fn from(value: MultiwayAcquisitionError) -> Self {
        Self::Acquisition(value)
    }
}

impl From<MultiwayScoringError> for ActiveMultiwayPreferenceSessionError {
    fn from(value: MultiwayScoringError) -> Self {
        Self::Scoring(value)
    }
}

/// Replay sequential five-outcome active preference learning for one rater.
///
/// The candidate answer remains evaluator-side until selection completes.
/// After one response is revealed, the target model is updated and held-out
/// metrics are recomputed. Candidate and held-out comparison-pairs are kept
/// disjoint even if their query IDs differ. The input population prior is
/// cloned, not mutated. Held-out labels are used only by the scoring path.
///
/// For live interaction, provide the actual participant response after the
/// selected query instead of reading an offline fixture's observed response.
pub fn run_active_multiway_preference_session(
    initial_model: &MultiwayPreferenceModel,
    target_rater_id: &str,
    candidates: &[ActiveMultiwayPreferenceCandidate],
    held_out: &[ActiveMultiwayPreferenceHeldOutPair],
    config: ActiveMultiwayPreferenceSessionConfig,
    strategy: MultiwayAcquisitionStrategy,
) -> Result<ActiveMultiwayPreferenceSessionResult, ActiveMultiwayPreferenceSessionError> {
    if target_rater_id.trim().is_empty() {
        return Err(ActiveMultiwayPreferenceSessionError::EmptyRaterId);
    }
    if candidates.is_empty() {
        return Err(ActiveMultiwayPreferenceSessionError::EmptyCandidates);
    }
    if held_out.is_empty() {
        return Err(ActiveMultiwayPreferenceSessionError::EmptyHeldOut);
    }
    if config.max_queries == 0 || !config.max_cost_units.is_finite() || config.max_cost_units <= 0.0
    {
        return Err(ActiveMultiwayPreferenceSessionError::InvalidBudget);
    }

    let mut query_ids = HashSet::new();
    let mut candidate_pairs = HashSet::new();
    for candidate in candidates {
        validate_active_multiway_pair(
            &candidate.query_id,
            &candidate.item_a_id,
            &candidate.item_b_id,
            &candidate.item_a,
            &candidate.item_b,
            candidate.context_completeness,
        )?;
        if !candidate.confidence.is_finite() || !(0.0..=1.0).contains(&candidate.confidence) {
            return Err(ActiveMultiwayPreferenceSessionError::InvalidConfidence {
                query_id: candidate.query_id.clone(),
                confidence: candidate.confidence,
            });
        }
        if !candidate.cost_units.is_finite() || candidate.cost_units <= 0.0 {
            return Err(ActiveMultiwayPreferenceSessionError::InvalidCost {
                query_id: candidate.query_id.clone(),
                cost_units: candidate.cost_units,
            });
        }
        if !query_ids.insert(candidate.query_id.clone()) {
            return Err(ActiveMultiwayPreferenceSessionError::DuplicateQueryId {
                query_id: candidate.query_id.clone(),
            });
        }
        let pair = canonical_item_pair(&candidate.item_a_id, &candidate.item_b_id);
        if !candidate_pairs.insert(pair) {
            return Err(
                ActiveMultiwayPreferenceSessionError::DuplicateComparisonPair {
                    item_a_id: candidate.item_a_id.clone(),
                    item_b_id: candidate.item_b_id.clone(),
                },
            );
        }
    }

    let mut held_out_query_ids = HashSet::new();
    let mut held_out_pairs = HashSet::new();
    for pair in held_out {
        validate_active_multiway_pair(
            &pair.query_id,
            &pair.item_a_id,
            &pair.item_b_id,
            &pair.item_a,
            &pair.item_b,
            pair.context_completeness,
        )?;
        if !held_out_query_ids.insert(pair.query_id.clone()) {
            return Err(ActiveMultiwayPreferenceSessionError::DuplicateQueryId {
                query_id: pair.query_id.clone(),
            });
        }
        if query_ids.contains(&pair.query_id) {
            return Err(
                ActiveMultiwayPreferenceSessionError::CandidateHeldOutQueryOverlap {
                    query_id: pair.query_id.clone(),
                },
            );
        }
        let pair_key = canonical_item_pair(&pair.item_a_id, &pair.item_b_id);
        if candidate_pairs.contains(&pair_key) || !held_out_pairs.insert(pair_key) {
            return Err(
                ActiveMultiwayPreferenceSessionError::CandidateHeldOutPairOverlap {
                    item_a_id: pair.item_a_id.clone(),
                    item_b_id: pair.item_b_id.clone(),
                },
            );
        }
    }

    let mut model = initial_model.clone();
    let mut selected_ids = HashSet::new();
    let mut selected_queries = Vec::new();
    let mut checkpoints = Vec::new();
    let mut total_cost = 0.0;

    checkpoints.push(ActiveMultiwayPreferenceCheckpoint {
        queries_asked: 0,
        cost_used: 0.0,
        held_out_metrics: score_active_multiway_holdout(&model, target_rater_id, held_out)?,
    });

    while selected_queries.len() < config.max_queries {
        let remaining_budget = config.max_cost_units - total_cost;
        if remaining_budget <= 1e-12 {
            break;
        }

        let mut available = Vec::new();
        for candidate in candidates {
            if selected_ids.contains(&candidate.query_id) {
                continue;
            }
            available.push(MultiwayPreferenceQueryCandidate {
                query_id: candidate.query_id.clone(),
                item_a_id: candidate.item_a_id.clone(),
                item_b_id: candidate.item_b_id.clone(),
                item_a: candidate.item_a,
                item_b: candidate.item_b,
                context_completeness: candidate.context_completeness,
                cost_units: candidate.cost_units,
            });
        }
        if available.is_empty() {
            break;
        }

        let acquisition = select_multiway_preference_queries(
            &model,
            &available,
            MultiwayAcquisitionBudget {
                max_queries: 1,
                max_cost_units: remaining_budget,
            },
            strategy,
        )?;
        let Some(mut selected) = acquisition.selected.into_iter().next() else {
            break;
        };

        let chosen = candidates
            .iter()
            .find(|candidate| candidate.query_id == selected.query_id)
            .ok_or_else(|| ActiveMultiwayPreferenceSessionError::DuplicateQueryId {
                query_id: selected.query_id.clone(),
            })?;

        // Evaluator-held response is first read after the comparison is chosen.
        model.train_pairwise(
            &chosen.item_a,
            &chosen.item_b,
            chosen.observed_response,
            chosen.context_completeness,
            chosen.confidence,
            PreferenceSource::Human,
        )?;
        selected_ids.insert(chosen.query_id.clone());
        total_cost += chosen.cost_units;
        selected.rank = selected_queries.len() + 1;
        selected_queries.push(selected);

        checkpoints.push(ActiveMultiwayPreferenceCheckpoint {
            queries_asked: selected_queries.len(),
            cost_used: total_cost,
            held_out_metrics: score_active_multiway_holdout(&model, target_rater_id, held_out)?,
        });
    }

    Ok(ActiveMultiwayPreferenceSessionResult {
        strategy,
        selected_queries,
        checkpoints,
        total_cost_units: total_cost,
        remaining_cost_units: (config.max_cost_units - total_cost).max(0.0),
        final_examples_seen: model.examples_seen(),
    })
}

fn validate_active_multiway_pair(
    query_id: &str,
    item_a_id: &str,
    item_b_id: &str,
    item_a: &AestheticScore,
    item_b: &AestheticScore,
    context_completeness: f64,
) -> Result<(), ActiveMultiwayPreferenceSessionError> {
    if query_id.trim().is_empty() {
        return Err(ActiveMultiwayPreferenceSessionError::EmptyQueryId {
            query_id: query_id.to_owned(),
        });
    }
    if item_a_id.trim().is_empty() || item_b_id.trim().is_empty() {
        return Err(ActiveMultiwayPreferenceSessionError::EmptyItemId {
            query_id: query_id.to_owned(),
        });
    }
    if item_a_id == item_b_id {
        return Err(ActiveMultiwayPreferenceSessionError::SameItem {
            query_id: query_id.to_owned(),
        });
    }
    // Uses the exact feature validation path employed by the learner.
    multiway_pair_features(item_a, item_b, context_completeness)?;
    Ok(())
}

fn canonical_item_pair(item_a_id: &str, item_b_id: &str) -> (String, String) {
    if item_a_id <= item_b_id {
        (item_a_id.to_owned(), item_b_id.to_owned())
    } else {
        (item_b_id.to_owned(), item_a_id.to_owned())
    }
}

fn score_active_multiway_holdout(
    model: &MultiwayPreferenceModel,
    rater_id: &str,
    held_out: &[ActiveMultiwayPreferenceHeldOutPair],
) -> Result<MultiwayPairwiseMetrics, ActiveMultiwayPreferenceSessionError> {
    let ratings = held_out
        .iter()
        .map(|pair| MultiwayPairwiseRating {
            query_id: pair.query_id.clone(),
            rater_id: rater_id.to_owned(),
            response: pair.observed_response,
        })
        .collect::<Vec<_>>();
    let mut predictions = Vec::with_capacity(held_out.len());
    for pair in held_out {
        let prediction = model.predict_for_rater(
            &pair.query_id,
            rater_id,
            &pair.item_a,
            &pair.item_b,
            pair.context_completeness,
        )?;
        predictions.push(prediction);
    }
    Ok(score_multiway_personalized(&ratings, &predictions)?)
}

fn categorical_entropy(probabilities: &[f64; 5]) -> f64 {
    probabilities
        .iter()
        .filter(|probability| **probability > 0.0)
        .map(|probability| -probability * probability.ln())
        .sum()
}

fn multiway_source_index(source: PreferenceSource) -> usize {
    match source {
        PreferenceSource::Human => 0,
        PreferenceSource::Population => 1,
        PreferenceSource::Analyst => 2,
        PreferenceSource::SelfCritic => 3,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum MultiwayScoringError {
    EmptyRatings,
    EmptyPredictions,
    EmptyIdentifier {
        field: &'static str,
        index: usize,
    },
    InvalidProbability {
        query_id: String,
        index: usize,
        value: f64,
    },
    ProbabilityMassMismatch {
        query_id: String,
        sum: f64,
    },
    DuplicateRating {
        query_id: String,
        rater_id: String,
    },
    DuplicatePopulationPrediction {
        query_id: String,
    },
    DuplicatePersonalizedPrediction {
        query_id: String,
        rater_id: String,
    },
    MissingPopulationPrediction {
        query_id: String,
    },
    UnexpectedPopulationPrediction {
        query_id: String,
    },
    MissingPersonalizedPrediction {
        query_id: String,
        rater_id: String,
    },
    UnexpectedPersonalizedPrediction {
        query_id: String,
        rater_id: String,
    },
}

impl fmt::Display for MultiwayScoringError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyRatings => write!(f, "at least one multiway human response is required"),
            Self::EmptyPredictions => write!(f, "at least one multiway prediction is required"),
            Self::EmptyIdentifier { field, index } => {
                write!(f, "{field} at row {index} must not be empty")
            }
            Self::InvalidProbability {
                query_id,
                index,
                value,
            } => write!(
                f,
                "multiway probability {index} for query {query_id} is invalid: {value}"
            ),
            Self::ProbabilityMassMismatch { query_id, sum } => write!(
                f,
                "multiway probabilities for query {query_id} sum to {sum}, expected 1"
            ),
            Self::DuplicateRating { query_id, rater_id } => {
                write!(
                    f,
                    "duplicate multiway rating for query {query_id} by rater {rater_id}"
                )
            }
            Self::DuplicatePopulationPrediction { query_id } => {
                write!(
                    f,
                    "duplicate multiway population prediction for query {query_id}"
                )
            }
            Self::DuplicatePersonalizedPrediction { query_id, rater_id } => write!(
                f,
                "duplicate multiway personalized prediction for query {query_id} by rater {rater_id}"
            ),
            Self::MissingPopulationPrediction { query_id } => {
                write!(
                    f,
                    "missing multiway population prediction for query {query_id}"
                )
            }
            Self::UnexpectedPopulationPrediction { query_id } => {
                write!(
                    f,
                    "multiway population prediction has no ratings for query {query_id}"
                )
            }
            Self::MissingPersonalizedPrediction { query_id, rater_id } => write!(
                f,
                "missing multiway prediction for query {query_id} by rater {rater_id}"
            ),
            Self::UnexpectedPersonalizedPrediction { query_id, rater_id } => write!(
                f,
                "multiway prediction has no matching rating for query {query_id} by rater {rater_id}"
            ),
        }
    }
}

impl std::error::Error for MultiwayScoringError {}

/// One population-level prediction for a comparison.
///
/// probability_a is the predicted probability that a randomly sampled member
/// of the target population prefers item A over item B.
#[derive(Debug, Clone, PartialEq)]
pub struct PopulationPairwisePrediction {
    pub query_id: String,
    pub probability_a: f64,
}

/// One known-user prediction for an exact rater/comparison pair.
#[derive(Debug, Clone, PartialEq)]
pub struct PersonalizedPairwisePrediction {
    pub query_id: String,
    pub rater_id: String,
    pub probability_a: f64,
}

/// Error returned by the adapter around Symthaea's existing TasteModel.
#[derive(Debug, Clone, PartialEq)]
pub enum TasteModelAdapterError {
    InvalidConfidence(f32),
    EmptyQueryId,
    InvalidScoreFeature {
        item: &'static str,
        feature: &'static str,
        value: f32,
    },
}

impl fmt::Display for TasteModelAdapterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfidence(value) => {
                write!(
                    f,
                    "pairwise confidence must be finite and in [0, 1], got {value}"
                )
            }
            Self::EmptyQueryId => write!(f, "query ID must not be empty"),
            Self::InvalidScoreFeature {
                item,
                feature,
                value,
            } => write!(
                f,
                "{item} aesthetic feature {feature} must be finite and in [0, 1], got {value}"
            ),
        }
    }
}

impl std::error::Error for TasteModelAdapterError {}

/// PsychBench adapter for Symthaea's existing four-feature TasteModel.
///
/// Create one adapter for a population model, or one adapter per participant
/// for a known-user model. Training provenance is preserved through
/// PreferenceSource; synthetic/self-critic data must not be relabelled Human.
/// The feature order matches TasteModel: order, complexity, harmony, Birkhoff.
#[derive(Debug, Clone)]
pub struct TasteModelPairwiseAdapter {
    model: TasteModel,
    covariance_observations: Vec<PreferenceCovarianceObservation>,
}

impl TasteModelPairwiseAdapter {
    pub fn new() -> Self {
        Self {
            model: TasteModel::new(),
            covariance_observations: Vec::new(),
        }
    }

    /// Update the underlying TasteModel using one explicit pairwise judgement.
    pub fn train_pairwise(
        &mut self,
        item_a: &AestheticScore,
        item_b: &AestheticScore,
        choice: PairwiseChoice,
        confidence: f32,
        source: PreferenceSource,
    ) -> Result<(), TasteModelAdapterError> {
        validate_aesthetic_score(item_a, "item A")?;
        validate_aesthetic_score(item_b, "item B")?;
        if !confidence.is_finite() || !(0.0..=1.0).contains(&confidence) {
            return Err(TasteModelAdapterError::InvalidConfidence(confidence));
        }

        let feature_difference = [
            f64::from(item_a.order - item_b.order),
            f64::from(item_a.complexity - item_b.complexity),
            f64::from(item_a.harmony - item_b.harmony),
            f64::from(item_a.birkhoff - item_b.birkhoff),
        ];
        match choice {
            PairwiseChoice::A => {
                self.model
                    .train_pairwise(item_a, item_b, confidence, source);
            }
            PairwiseChoice::B => {
                self.model
                    .train_pairwise(item_b, item_a, confidence, source);
            }
        }
        self.covariance_observations
            .push(PreferenceCovarianceObservation {
                feature_difference,
                confidence_weight: f64::from(confidence),
            });
        Ok(())
    }

    /// Predict the probability that item A is preferred to item B.
    ///
    /// This is the Bradley-Terry probability implied by TasteModel's learned
    /// linear utility difference. It is a model prediction, not a calibrated
    /// human preference probability until evaluated on held-out human ratings.
    pub fn predict(
        &self,
        query_id: &str,
        item_a: &AestheticScore,
        item_b: &AestheticScore,
    ) -> Result<PopulationPairwisePrediction, TasteModelAdapterError> {
        if query_id.trim().is_empty() {
            return Err(TasteModelAdapterError::EmptyQueryId);
        }
        validate_aesthetic_score(item_a, "item A")?;
        validate_aesthetic_score(item_b, "item B")?;

        let difference = [
            item_a.order - item_b.order,
            item_a.complexity - item_b.complexity,
            item_a.harmony - item_b.harmony,
            item_a.birkhoff - item_b.birkhoff,
        ];
        let logit = self
            .model
            .weights()
            .iter()
            .zip(difference)
            .map(|(weight, feature)| weight * feature)
            .sum::<f32>()
            .clamp(-20.0, 20.0);
        let probability_a = 1.0 / (1.0 + (-logit).exp());

        Ok(PopulationPairwisePrediction {
            query_id: query_id.to_owned(),
            probability_a: f64::from(probability_a),
        })
    }

    /// Estimate the local preference-parameter covariance from the
    /// adapter's own pairwise training history and current TasteModel weights.
    pub fn estimate_covariance(
        &self,
        prior_precision: f64,
    ) -> Result<PreferenceCovariance, CovarianceEstimationError> {
        let weights = std::array::from_fn(|index| f64::from(self.model.weights()[index]));
        estimate_preference_covariance(&weights, &self.covariance_observations, prior_precision)
    }

    pub fn covariance_observations(&self) -> usize {
        self.covariance_observations.len()
    }

    pub fn examples_seen(&self) -> usize {
        self.model.examples_seen()
    }

    pub fn source_count(&self, source: PreferenceSource) -> usize {
        self.model.source_count(source)
    }

    pub fn weights(&self) -> &[f32; 4] {
        self.model.weights()
    }
}

impl Default for TasteModelPairwiseAdapter {
    fn default() -> Self {
        Self::new()
    }
}

fn validate_aesthetic_score(
    score: &AestheticScore,
    item: &'static str,
) -> Result<(), TasteModelAdapterError> {
    for (feature, value) in [
        ("order", score.order),
        ("complexity", score.complexity),
        ("harmony", score.harmony),
        ("birkhoff", score.birkhoff),
    ] {
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(TasteModelAdapterError::InvalidScoreFeature {
                item,
                feature,
                value,
            });
        }
    }
    Ok(())
}

/// Pairwise prediction quality. Lower Brier/log loss is better; higher
/// accuracy is better. Query-macro metrics weight each comparison equally.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairwiseMetrics {
    pub queries: usize,
    pub raters: usize,
    pub ratings: usize,
    pub brier_score: f64,
    pub log_loss: f64,
    pub accuracy: f64,
    /// Mean of A and B recall. None when one class is absent from the sample.
    pub class_balanced_accuracy: Option<f64>,
    /// Counts in [A, B] order.
    pub choice_counts: [usize; 2],
    /// Rows are observed [A, B], columns are predicted [A, B].
    pub confusion_matrix: [[usize; 2]; 2],
    pub query_macro_brier_score: f64,
    pub query_macro_log_loss: f64,
    pub query_macro_accuracy: f64,
}

/// Pairwise scorer errors. Inputs fail closed; no malformed observations are
/// silently dropped or clamped.
#[derive(Debug, Clone, PartialEq)]
pub enum PairwiseScoringError {
    EmptyRatings,
    EmptyPredictions,
    EmptyIdentifier { field: &'static str, index: usize },
    InvalidProbability { query_id: String, probability: f64 },
    DuplicateRating { query_id: String, rater_id: String },
    DuplicatePopulationPrediction { query_id: String },
    DuplicatePersonalizedPrediction { query_id: String, rater_id: String },
    MissingPopulationPrediction { query_id: String },
    UnexpectedPopulationPrediction { query_id: String },
    MissingPersonalizedPrediction { query_id: String, rater_id: String },
    UnexpectedPersonalizedPrediction { query_id: String, rater_id: String },
}

impl fmt::Display for PairwiseScoringError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyRatings => write!(f, "at least one pairwise rating is required"),
            Self::EmptyPredictions => write!(f, "at least one pairwise prediction is required"),
            Self::EmptyIdentifier { field, index } => {
                write!(f, "{field} at row {index} must not be empty")
            }
            Self::InvalidProbability {
                query_id,
                probability,
            } => write!(
                f,
                "probability for query {query_id} must be finite and in [0, 1], got {probability}"
            ),
            Self::DuplicateRating { query_id, rater_id } => {
                write!(
                    f,
                    "duplicate rating for query {query_id} by rater {rater_id}"
                )
            }
            Self::DuplicatePopulationPrediction { query_id } => {
                write!(f, "duplicate population prediction for query {query_id}")
            }
            Self::DuplicatePersonalizedPrediction { query_id, rater_id } => write!(
                f,
                "duplicate personalized prediction for query {query_id} by rater {rater_id}"
            ),
            Self::MissingPopulationPrediction { query_id } => {
                write!(f, "missing population prediction for query {query_id}")
            }
            Self::UnexpectedPopulationPrediction { query_id } => {
                write!(f, "prediction has no ratings for query {query_id}")
            }
            Self::MissingPersonalizedPrediction { query_id, rater_id } => write!(
                f,
                "missing personalized prediction for query {query_id} by rater {rater_id}"
            ),
            Self::UnexpectedPersonalizedPrediction { query_id, rater_id } => write!(
                f,
                "prediction has no matching rating for query {query_id} by rater {rater_id}"
            ),
        }
    }
}

impl std::error::Error for PairwiseScoringError {}

/// Score a population predictor against the full set of individual rater
/// decisions. Disagreement remains visible in the per-rating proper scores.
pub fn score_pairwise_population(
    ratings: &[PairwiseRating],
    predictions: &[PopulationPairwisePrediction],
) -> Result<PairwiseMetrics, PairwiseScoringError> {
    if ratings.is_empty() {
        return Err(PairwiseScoringError::EmptyRatings);
    }
    if predictions.is_empty() {
        return Err(PairwiseScoringError::EmptyPredictions);
    }

    let mut prediction_by_query = HashMap::new();
    for (index, prediction) in predictions.iter().enumerate() {
        validate_identifier("query_id", &prediction.query_id, index)?;
        validate_probability(&prediction.query_id, prediction.probability_a)?;
        if prediction_by_query
            .insert(prediction.query_id.clone(), prediction.probability_a)
            .is_some()
        {
            return Err(PairwiseScoringError::DuplicatePopulationPrediction {
                query_id: prediction.query_id.clone(),
            });
        }
    }

    let mut seen = HashSet::new();
    let mut query_ids = HashSet::new();
    let mut rater_ids = HashSet::new();
    let mut query_sums: HashMap<String, (f64, f64, usize, usize)> = HashMap::new();
    let mut brier_sum = 0.0;
    let mut log_loss_sum = 0.0;
    let mut correct = 0usize;
    let mut choice_counts = [0usize; 2];
    let mut confusion_matrix = [[0usize; 2]; 2];

    for (index, rating) in ratings.iter().enumerate() {
        validate_rating_identifiers(rating, index)?;
        let key = (rating.query_id.clone(), rating.rater_id.clone());
        if !seen.insert(key) {
            return Err(PairwiseScoringError::DuplicateRating {
                query_id: rating.query_id.clone(),
                rater_id: rating.rater_id.clone(),
            });
        }
        let probability_a = *prediction_by_query.get(&rating.query_id).ok_or_else(|| {
            PairwiseScoringError::MissingPopulationPrediction {
                query_id: rating.query_id.clone(),
            }
        })?;
        query_ids.insert(rating.query_id.clone());
        rater_ids.insert(rating.rater_id.clone());
        let outcome_a = if rating.choice == PairwiseChoice::A {
            1.0
        } else {
            0.0
        };
        let (brier, log_loss, is_correct) = per_rating_scores(probability_a, outcome_a);
        let actual_index = if rating.choice == PairwiseChoice::A {
            0
        } else {
            1
        };
        let predicted_index = if probability_a >= 0.5 { 0 } else { 1 };
        choice_counts[actual_index] += 1;
        confusion_matrix[actual_index][predicted_index] += 1;
        brier_sum += brier;
        log_loss_sum += log_loss;
        correct += if is_correct { 1 } else { 0 };
        let sums = query_sums
            .entry(rating.query_id.clone())
            .or_insert((0.0, 0.0, 0, 0));
        sums.0 += brier;
        sums.1 += log_loss;
        sums.2 += if is_correct { 1 } else { 0 };
        sums.3 += 1;
    }

    for query_id in prediction_by_query.keys() {
        if !query_ids.contains(query_id) {
            return Err(PairwiseScoringError::UnexpectedPopulationPrediction {
                query_id: query_id.clone(),
            });
        }
    }

    Ok(aggregate_pairwise_metrics(
        ratings.len(),
        query_ids.len(),
        rater_ids.len(),
        brier_sum,
        log_loss_sum,
        correct,
        choice_counts,
        confusion_matrix,
        &query_sums,
    ))
}

/// Score a personalized predictor against exact rater/query matches.
pub fn score_pairwise_personalized(
    ratings: &[PairwiseRating],
    predictions: &[PersonalizedPairwisePrediction],
) -> Result<PairwiseMetrics, PairwiseScoringError> {
    if ratings.is_empty() {
        return Err(PairwiseScoringError::EmptyRatings);
    }
    if predictions.is_empty() {
        return Err(PairwiseScoringError::EmptyPredictions);
    }

    let mut prediction_by_pair = HashMap::new();
    for (index, prediction) in predictions.iter().enumerate() {
        validate_identifier("query_id", &prediction.query_id, index)?;
        validate_identifier("rater_id", &prediction.rater_id, index)?;
        validate_probability(&prediction.query_id, prediction.probability_a)?;
        let key = (prediction.query_id.clone(), prediction.rater_id.clone());
        if prediction_by_pair
            .insert(key, prediction.probability_a)
            .is_some()
        {
            return Err(PairwiseScoringError::DuplicatePersonalizedPrediction {
                query_id: prediction.query_id.clone(),
                rater_id: prediction.rater_id.clone(),
            });
        }
    }

    let mut seen = HashSet::new();
    let mut query_ids = HashSet::new();
    let mut rater_ids = HashSet::new();
    let mut query_sums: HashMap<String, (f64, f64, usize, usize)> = HashMap::new();
    let mut brier_sum = 0.0;
    let mut log_loss_sum = 0.0;
    let mut correct = 0usize;
    let mut choice_counts = [0usize; 2];
    let mut confusion_matrix = [[0usize; 2]; 2];

    for (index, rating) in ratings.iter().enumerate() {
        validate_rating_identifiers(rating, index)?;
        let key = (rating.query_id.clone(), rating.rater_id.clone());
        if !seen.insert(key.clone()) {
            return Err(PairwiseScoringError::DuplicateRating {
                query_id: rating.query_id.clone(),
                rater_id: rating.rater_id.clone(),
            });
        }
        let probability_a = *prediction_by_pair.get(&key).ok_or_else(|| {
            PairwiseScoringError::MissingPersonalizedPrediction {
                query_id: rating.query_id.clone(),
                rater_id: rating.rater_id.clone(),
            }
        })?;
        query_ids.insert(rating.query_id.clone());
        rater_ids.insert(rating.rater_id.clone());
        let outcome_a = if rating.choice == PairwiseChoice::A {
            1.0
        } else {
            0.0
        };
        let (brier, log_loss, is_correct) = per_rating_scores(probability_a, outcome_a);
        let actual_index = if rating.choice == PairwiseChoice::A {
            0
        } else {
            1
        };
        let predicted_index = if probability_a >= 0.5 { 0 } else { 1 };
        choice_counts[actual_index] += 1;
        confusion_matrix[actual_index][predicted_index] += 1;
        brier_sum += brier;
        log_loss_sum += log_loss;
        correct += if is_correct { 1 } else { 0 };
        let sums = query_sums
            .entry(rating.query_id.clone())
            .or_insert((0.0, 0.0, 0, 0));
        sums.0 += brier;
        sums.1 += log_loss;
        sums.2 += if is_correct { 1 } else { 0 };
        sums.3 += 1;
    }

    for (query_id, rater_id) in prediction_by_pair.keys() {
        if !seen.contains(&(query_id.clone(), rater_id.clone())) {
            return Err(PairwiseScoringError::UnexpectedPersonalizedPrediction {
                query_id: query_id.clone(),
                rater_id: rater_id.clone(),
            });
        }
    }

    Ok(aggregate_pairwise_metrics(
        ratings.len(),
        query_ids.len(),
        rater_ids.len(),
        brier_sum,
        log_loss_sum,
        correct,
        choice_counts,
        confusion_matrix,
        &query_sums,
    ))
}

/// Nominal inter-rater reliability diagnostics for the five response classes.
///
/// Krippendorff's alpha compares observed pairwise disagreement within each
/// query to disagreement expected from the pooled response prevalence. It
/// accommodates varying numbers of ratings per query. Alpha is undefined when
/// there is no pooled class variation; that is reported as None rather than
/// manufacturing a perfect-reliability score.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultiwayHumanReliability {
    pub queries: usize,
    pub raters: usize,
    pub responses: usize,
    pub observed_disagreement: f64,
    pub expected_disagreement: f64,
    pub krippendorff_alpha_nominal: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum MultiwayReliabilityError {
    EmptyRatings,
    EmptyIdentifier { field: &'static str, index: usize },
    DuplicateRating { query_id: String, rater_id: String },
}

impl fmt::Display for MultiwayReliabilityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyRatings => {
                write!(f, "at least one human response is required for reliability")
            }
            Self::EmptyIdentifier { field, index } => {
                write!(f, "{field} at reliability row {index} must not be empty")
            }
            Self::DuplicateRating { query_id, rater_id } => {
                write!(
                    f,
                    "duplicate reliability response for query {query_id} by rater {rater_id}"
                )
            }
        }
    }
}

impl std::error::Error for MultiwayReliabilityError {}

/// Compute nominal Krippendorff alpha over individual rater×query labels.
///
/// Queries with fewer than two responses contribute no observed within-query
/// pair; all ratings still contribute to pooled expected disagreement. This is
/// a descriptive reliability estimate, not a confidence interval. Bootstrap
/// uncertainty must resample raters and query clusters.
pub fn score_multiway_human_reliability(
    ratings: &[MultiwayPairwiseRating],
) -> Result<MultiwayHumanReliability, MultiwayReliabilityError> {
    if ratings.is_empty() {
        return Err(MultiwayReliabilityError::EmptyRatings);
    }

    let mut responses_by_query: HashMap<String, [usize; 5]> = HashMap::new();
    let mut seen = HashSet::new();
    let mut raters = HashSet::new();
    let mut global_counts = [0usize; 5];

    for (index, rating) in ratings.iter().enumerate() {
        if rating.query_id.trim().is_empty() {
            return Err(MultiwayReliabilityError::EmptyIdentifier {
                field: "query_id",
                index,
            });
        }
        if rating.rater_id.trim().is_empty() {
            return Err(MultiwayReliabilityError::EmptyIdentifier {
                field: "rater_id",
                index,
            });
        }
        if !seen.insert((rating.query_id.clone(), rating.rater_id.clone())) {
            return Err(MultiwayReliabilityError::DuplicateRating {
                query_id: rating.query_id.clone(),
                rater_id: rating.rater_id.clone(),
            });
        }
        raters.insert(rating.rater_id.clone());
        let class_index = rating.response.index();
        global_counts[class_index] += 1;
        responses_by_query
            .entry(rating.query_id.clone())
            .or_insert([0usize; 5])[class_index] += 1;
    }

    let mut observed_disagreement_pairs = 0.0;
    let mut observed_pair_count = 0.0;
    for counts in responses_by_query.values() {
        let total = counts.iter().sum::<usize>();
        if total < 2 {
            continue;
        }
        let total_f = total as f64;
        let same_class_pairs = counts
            .iter()
            .map(|count| {
                let count = *count as f64;
                count * (count - 1.0)
            })
            .sum::<f64>();
        let all_pairs = total_f * (total_f - 1.0);
        observed_disagreement_pairs += all_pairs - same_class_pairs;
        observed_pair_count += all_pairs;
    }

    let observed_disagreement = if observed_pair_count > 0.0 {
        observed_disagreement_pairs / observed_pair_count
    } else {
        0.0
    };

    let total_responses = ratings.len() as f64;
    let same_class_global_pairs = global_counts
        .iter()
        .map(|count| {
            let count = *count as f64;
            count * (count - 1.0)
        })
        .sum::<f64>();
    let all_global_pairs = total_responses * (total_responses - 1.0);
    let expected_disagreement = if ratings.len() >= 2 {
        (all_global_pairs - same_class_global_pairs) / all_global_pairs
    } else {
        0.0
    };

    let alpha = if expected_disagreement > 0.0 && observed_pair_count > 0.0 {
        Some(1.0 - observed_disagreement / expected_disagreement)
    } else {
        None
    };

    Ok(MultiwayHumanReliability {
        queries: responses_by_query.len(),
        raters: raters.len(),
        responses: ratings.len(),
        observed_disagreement,
        expected_disagreement,
        krippendorff_alpha_nominal: alpha,
    })
}

/// Score a population distribution over A/B/tie/neither/insufficient-context.
///
/// Individual responses are scored as observed; the result never collapses
/// ties or neither judgments into an A/B majority. Query-macro scores give
/// every comparison equal weight regardless of annotation count.
pub fn score_multiway_population(
    ratings: &[MultiwayPairwiseRating],
    predictions: &[PopulationMultiwayPrediction],
) -> Result<MultiwayPairwiseMetrics, MultiwayScoringError> {
    if ratings.is_empty() {
        return Err(MultiwayScoringError::EmptyRatings);
    }
    if predictions.is_empty() {
        return Err(MultiwayScoringError::EmptyPredictions);
    }

    let mut prediction_by_query = HashMap::new();
    for (index, prediction) in predictions.iter().enumerate() {
        validate_multiway_identifier("query_id", &prediction.query_id, index)?;
        validate_multiway_probabilities(&prediction.query_id, &prediction.probabilities)?;
        if prediction_by_query
            .insert(prediction.query_id.clone(), prediction.probabilities)
            .is_some()
        {
            return Err(MultiwayScoringError::DuplicatePopulationPrediction {
                query_id: prediction.query_id.clone(),
            });
        }
    }

    let mut seen = HashSet::new();
    let mut query_ids = HashSet::new();
    let mut rater_ids = HashSet::new();
    let mut query_sums: HashMap<String, (f64, f64, usize, usize)> = HashMap::new();
    let mut response_counts = [0usize; 5];
    let mut confusion_matrix = [[0usize; 5]; 5];
    let mut calibration = MultiwayCalibrationAccumulator::default();
    let mut brier_sum = 0.0;
    let mut log_loss_sum = 0.0;
    let mut correct = 0usize;

    for (index, rating) in ratings.iter().enumerate() {
        validate_multiway_rating_ids(rating, index)?;
        if !seen.insert((rating.query_id.clone(), rating.rater_id.clone())) {
            return Err(MultiwayScoringError::DuplicateRating {
                query_id: rating.query_id.clone(),
                rater_id: rating.rater_id.clone(),
            });
        }
        let probabilities = *prediction_by_query.get(&rating.query_id).ok_or_else(|| {
            MultiwayScoringError::MissingPopulationPrediction {
                query_id: rating.query_id.clone(),
            }
        })?;
        query_ids.insert(rating.query_id.clone());
        rater_ids.insert(rating.rater_id.clone());
        let response_index = rating.response.index();
        response_counts[response_index] += 1;
        let (brier, log_loss, predicted_index) =
            multiway_response_scores(&probabilities, response_index);
        brier_sum += brier;
        log_loss_sum += log_loss;
        correct += if predicted_index == response_index {
            1
        } else {
            0
        };
        confusion_matrix[response_index][predicted_index] += 1;
        calibration.observe(&probabilities, response_index);

        let sums = query_sums
            .entry(rating.query_id.clone())
            .or_insert((0.0, 0.0, 0, 0));
        sums.0 += brier;
        sums.1 += log_loss;
        sums.2 += if predicted_index == response_index {
            1
        } else {
            0
        };
        sums.3 += 1;
    }

    for query_id in prediction_by_query.keys() {
        if !query_ids.contains(query_id) {
            return Err(MultiwayScoringError::UnexpectedPopulationPrediction {
                query_id: query_id.clone(),
            });
        }
    }

    Ok(aggregate_multiway_metrics(
        ratings.len(),
        query_ids.len(),
        rater_ids.len(),
        response_counts,
        confusion_matrix,
        calibration,
        brier_sum,
        log_loss_sum,
        correct,
        &query_sums,
    ))
}

/// Score known-user multiway distributions on exact (query, rater) pairs.
pub fn score_multiway_personalized(
    ratings: &[MultiwayPairwiseRating],
    predictions: &[PersonalizedMultiwayPrediction],
) -> Result<MultiwayPairwiseMetrics, MultiwayScoringError> {
    if ratings.is_empty() {
        return Err(MultiwayScoringError::EmptyRatings);
    }
    if predictions.is_empty() {
        return Err(MultiwayScoringError::EmptyPredictions);
    }

    let mut prediction_by_pair = HashMap::new();
    for (index, prediction) in predictions.iter().enumerate() {
        validate_multiway_identifier("query_id", &prediction.query_id, index)?;
        validate_multiway_identifier("rater_id", &prediction.rater_id, index)?;
        validate_multiway_probabilities(&prediction.query_id, &prediction.probabilities)?;
        if prediction_by_pair
            .insert(
                (prediction.query_id.clone(), prediction.rater_id.clone()),
                prediction.probabilities,
            )
            .is_some()
        {
            return Err(MultiwayScoringError::DuplicatePersonalizedPrediction {
                query_id: prediction.query_id.clone(),
                rater_id: prediction.rater_id.clone(),
            });
        }
    }

    let mut seen = HashSet::new();
    let mut query_ids = HashSet::new();
    let mut rater_ids = HashSet::new();
    let mut query_sums: HashMap<String, (f64, f64, usize, usize)> = HashMap::new();
    let mut response_counts = [0usize; 5];
    let mut confusion_matrix = [[0usize; 5]; 5];
    let mut calibration = MultiwayCalibrationAccumulator::default();
    let mut brier_sum = 0.0;
    let mut log_loss_sum = 0.0;
    let mut correct = 0usize;

    for (index, rating) in ratings.iter().enumerate() {
        validate_multiway_rating_ids(rating, index)?;
        let key = (rating.query_id.clone(), rating.rater_id.clone());
        if !seen.insert(key.clone()) {
            return Err(MultiwayScoringError::DuplicateRating {
                query_id: rating.query_id.clone(),
                rater_id: rating.rater_id.clone(),
            });
        }
        let probabilities = *prediction_by_pair.get(&key).ok_or_else(|| {
            MultiwayScoringError::MissingPersonalizedPrediction {
                query_id: rating.query_id.clone(),
                rater_id: rating.rater_id.clone(),
            }
        })?;
        query_ids.insert(rating.query_id.clone());
        rater_ids.insert(rating.rater_id.clone());
        let response_index = rating.response.index();
        response_counts[response_index] += 1;
        let (brier, log_loss, predicted_index) =
            multiway_response_scores(&probabilities, response_index);
        brier_sum += brier;
        log_loss_sum += log_loss;
        correct += if predicted_index == response_index {
            1
        } else {
            0
        };
        confusion_matrix[response_index][predicted_index] += 1;
        calibration.observe(&probabilities, response_index);

        let sums = query_sums
            .entry(rating.query_id.clone())
            .or_insert((0.0, 0.0, 0, 0));
        sums.0 += brier;
        sums.1 += log_loss;
        sums.2 += if predicted_index == response_index {
            1
        } else {
            0
        };
        sums.3 += 1;
    }

    for (query_id, rater_id) in prediction_by_pair.keys() {
        if !seen.contains(&(query_id.clone(), rater_id.clone())) {
            return Err(MultiwayScoringError::UnexpectedPersonalizedPrediction {
                query_id: query_id.clone(),
                rater_id: rater_id.clone(),
            });
        }
    }

    Ok(aggregate_multiway_metrics(
        ratings.len(),
        query_ids.len(),
        rater_ids.len(),
        response_counts,
        confusion_matrix,
        calibration,
        brier_sum,
        log_loss_sum,
        correct,
        &query_sums,
    ))
}

fn validate_multiway_identifier(
    field: &'static str,
    value: &str,
    index: usize,
) -> Result<(), MultiwayScoringError> {
    if value.trim().is_empty() {
        return Err(MultiwayScoringError::EmptyIdentifier { field, index });
    }
    Ok(())
}

fn validate_multiway_rating_ids(
    rating: &MultiwayPairwiseRating,
    index: usize,
) -> Result<(), MultiwayScoringError> {
    validate_multiway_identifier("query_id", &rating.query_id, index)?;
    validate_multiway_identifier("rater_id", &rating.rater_id, index)
}

fn validate_multiway_probabilities(
    query_id: &str,
    probabilities: &[f64; 5],
) -> Result<(), MultiwayScoringError> {
    let mut sum = 0.0;
    for (index, value) in probabilities.iter().enumerate() {
        if !value.is_finite() || !(0.0..=1.0).contains(value) {
            return Err(MultiwayScoringError::InvalidProbability {
                query_id: query_id.to_owned(),
                index,
                value: *value,
            });
        }
        sum += value;
    }
    if (sum - 1.0).abs() > 1e-6 {
        return Err(MultiwayScoringError::ProbabilityMassMismatch {
            query_id: query_id.to_owned(),
            sum,
        });
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, Default)]
struct MultiwayCalibrationBin {
    count: usize,
    probability_sum: f64,
    positive_count: usize,
}

#[derive(Debug, Clone, Copy, Default)]
struct MultiwayCalibrationAccumulator {
    bins: [[MultiwayCalibrationBin; 10]; 5],
}

impl MultiwayCalibrationAccumulator {
    fn observe(&mut self, probabilities: &[f64; 5], response_index: usize) {
        for class_index in 0..5 {
            let bin_index = ((probabilities[class_index] * 10.0).floor() as usize).min(9);
            let bin = &mut self.bins[class_index][bin_index];
            bin.count += 1;
            bin.probability_sum += probabilities[class_index];
            if class_index == response_index {
                bin.positive_count += 1;
            }
        }
    }

    fn classwise_ece(&self, total_responses: usize) -> [f64; 5] {
        std::array::from_fn(|class_index| {
            self.bins[class_index]
                .iter()
                .filter(|bin| bin.count > 0)
                .map(|bin| {
                    let count = bin.count as f64;
                    let mean_probability = bin.probability_sum / count;
                    let observed_frequency = bin.positive_count as f64 / count;
                    count / total_responses as f64 * (mean_probability - observed_frequency).abs()
                })
                .sum()
        })
    }
}

fn multiway_response_scores(probabilities: &[f64; 5], response_index: usize) -> (f64, f64, usize) {
    let brier = probabilities
        .iter()
        .enumerate()
        .map(|(index, probability)| {
            let outcome = if index == response_index { 1.0 } else { 0.0 };
            (probability - outcome).powi(2)
        })
        .sum::<f64>();
    let log_loss = -probabilities[response_index].max(1e-15).ln();
    let predicted = probabilities
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .map(|(index, _)| index)
        .unwrap_or(0);
    (brier, log_loss, predicted)
}

#[allow(clippy::too_many_arguments)]
fn aggregate_multiway_metrics(
    responses: usize,
    queries: usize,
    raters: usize,
    response_counts: [usize; 5],
    confusion_matrix: [[usize; 5]; 5],
    calibration: MultiwayCalibrationAccumulator,
    brier_sum: f64,
    log_loss_sum: f64,
    correct: usize,
    query_sums: &HashMap<String, (f64, f64, usize, usize)>,
) -> MultiwayPairwiseMetrics {
    let query_count = query_sums.len() as f64;
    let mut macro_brier = 0.0;
    let mut macro_log_loss = 0.0;
    let mut macro_accuracy = 0.0;
    for (brier, log_loss, query_correct, query_responses) in query_sums.values() {
        let query_responses = *query_responses as f64;
        macro_brier += (*brier / query_responses) / query_count;
        macro_log_loss += (*log_loss / query_responses) / query_count;
        macro_accuracy += (*query_correct as f64 / query_responses) / query_count;
    }

    let mut class_recall_sum = 0.0;
    let mut observed_class_count = 0usize;
    for class_index in 0..5 {
        let observed = confusion_matrix[class_index].iter().sum::<usize>();
        if observed > 0 {
            class_recall_sum += confusion_matrix[class_index][class_index] as f64 / observed as f64;
            observed_class_count += 1;
        }
    }
    let class_balanced_accuracy =
        (observed_class_count > 0).then_some(class_recall_sum / observed_class_count as f64);
    let classwise_ece_10_bin = calibration.classwise_ece(responses);
    let mean_classwise_ece_10_bin =
        classwise_ece_10_bin.iter().sum::<f64>() / classwise_ece_10_bin.len() as f64;

    MultiwayPairwiseMetrics {
        queries,
        raters,
        responses,
        brier_score: brier_sum / responses as f64,
        log_loss: log_loss_sum / responses as f64,
        accuracy: correct as f64 / responses as f64,
        class_balanced_accuracy,
        classwise_ece_10_bin,
        mean_classwise_ece_10_bin,
        query_macro_brier_score: macro_brier,
        query_macro_log_loss: macro_log_loss,
        query_macro_accuracy: macro_accuracy,
        response_counts,
        confusion_matrix,
    }
}

fn aggregate_pairwise_metrics(
    ratings: usize,
    queries: usize,
    raters: usize,
    brier_sum: f64,
    log_loss_sum: f64,
    correct: usize,
    choice_counts: [usize; 2],
    confusion_matrix: [[usize; 2]; 2],
    query_sums: &HashMap<String, (f64, f64, usize, usize)>,
) -> PairwiseMetrics {
    let query_count = query_sums.len() as f64;
    let mut macro_brier = 0.0;
    let mut macro_log_loss = 0.0;
    let mut macro_accuracy = 0.0;
    for (brier, log_loss, query_correct, query_ratings) in query_sums.values() {
        let query_ratings = *query_ratings as f64;
        macro_brier += (*brier / query_ratings) / query_count;
        macro_log_loss += (*log_loss / query_ratings) / query_count;
        macro_accuracy += (*query_correct as f64 / query_ratings) / query_count;
    }

    let class_balanced_accuracy = if choice_counts.iter().all(|count| *count > 0) {
        let recall_a = confusion_matrix[0][0] as f64 / choice_counts[0] as f64;
        let recall_b = confusion_matrix[1][1] as f64 / choice_counts[1] as f64;
        Some((recall_a + recall_b) / 2.0)
    } else {
        None
    };

    PairwiseMetrics {
        queries,
        raters,
        ratings,
        brier_score: brier_sum / ratings as f64,
        log_loss: log_loss_sum / ratings as f64,
        accuracy: correct as f64 / ratings as f64,
        class_balanced_accuracy,
        choice_counts,
        confusion_matrix,
        query_macro_brier_score: macro_brier,
        query_macro_log_loss: macro_log_loss,
        query_macro_accuracy: macro_accuracy,
    }
}

fn validate_identifier(
    field: &'static str,
    value: &str,
    index: usize,
) -> Result<(), PairwiseScoringError> {
    if value.trim().is_empty() {
        return Err(PairwiseScoringError::EmptyIdentifier { field, index });
    }
    Ok(())
}

fn validate_rating_identifiers(
    rating: &PairwiseRating,
    index: usize,
) -> Result<(), PairwiseScoringError> {
    validate_identifier("query_id", &rating.query_id, index)?;
    validate_identifier("rater_id", &rating.rater_id, index)
}

fn validate_probability(query_id: &str, probability: f64) -> Result<(), PairwiseScoringError> {
    if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
        return Err(PairwiseScoringError::InvalidProbability {
            query_id: query_id.to_owned(),
            probability,
        });
    }
    Ok(())
}

fn per_rating_scores(probability_a: f64, outcome_a: f64) -> (f64, f64, bool) {
    let brier = (probability_a - outcome_a).powi(2);
    let clipped_a = probability_a.clamp(1e-15, 1.0 - 1e-15);
    let log_loss = if outcome_a == 1.0 {
        -clipped_a.ln()
    } else {
        -(1.0 - clipped_a).ln()
    };
    (
        brier,
        log_loss,
        (probability_a >= 0.5) == (outcome_a == 1.0),
    )
}

/// One candidate comparison that may be asked of a user.
///
/// feature_difference is x_A - x_B in the current four-dimensional preference
/// model's feature space. probability_a is the model's current estimate that A
/// will be preferred. cost_units are evaluator-declared user-effort units.
#[derive(Debug, Clone, PartialEq)]
pub struct PreferenceQueryCandidate {
    pub query_id: String,
    pub item_a_id: String,
    pub item_b_id: String,
    pub probability_a: f64,
    pub feature_difference: [f64; 4],
    pub cost_units: f64,
}

/// Current covariance estimate for the four latent preference coefficients.
pub type PreferenceCovariance = [[f64; 4]; 4];

/// Acquisition policies to compare under identical candidate sets and budgets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcquisitionStrategy {
    /// Local logistic/Fisher D-optimal gain using the supplied parameter
    /// covariance and the rank-one determinant lemma.
    FisherDOptimal,
    /// Predictive binary entropy, normalized by user-effort cost. This is a
    /// simpler uncertainty baseline and does not use parameter geometry.
    PredictiveEntropy,
    /// Deterministic seeded random ordering, independent of preference content.
    Random { seed: u64 },
}

/// Selection limits. Budgets are benchmark-internal cost units, not seconds,
/// money, tokens, or physiological burden unless separately calibrated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcquisitionBudget {
    pub max_queries: usize,
    pub max_cost_units: f64,
}

/// One selected comparison, with its acquisition score and predicted utility.
#[derive(Debug, Clone, PartialEq)]
pub struct SelectedPreferenceQuery {
    pub rank: usize,
    pub query_id: String,
    pub item_a_id: String,
    pub item_b_id: String,
    /// Acquisition score used to order the candidate.
    pub selection_score: f64,
    /// Fisher/D-optimal log-volume gain in nats; None for non-D-optimal policies.
    pub fisher_gain_nats: Option<f64>,
    pub cost_units: f64,
}

/// Acquisition trace and budget accounting.
#[derive(Debug, Clone, PartialEq)]
pub struct AcquisitionResult {
    pub strategy: AcquisitionStrategy,
    pub selected: Vec<SelectedPreferenceQuery>,
    pub queries_considered: usize,
    pub total_cost_units: f64,
    pub remaining_cost_units: f64,
}

/// Acquisition input errors. Covariance validation is specific to the
/// Fisher/D-optimal policy; other policies do not need it.
#[derive(Debug, Clone, PartialEq)]
pub enum AcquisitionError {
    InvalidBudget,
    EmptyQueryId { index: usize },
    EmptyItemId { index: usize },
    SameItem { query_id: String },
    DuplicateQueryId { query_id: String },
    InvalidProbability { query_id: String, probability: f64 },
    InvalidCost { query_id: String, cost_units: f64 },
    NonFiniteFeature { query_id: String, index: usize },
    CovarianceRequired,
    NonFiniteCovariance { row: usize, column: usize },
    AsymmetricCovariance { row: usize, column: usize },
    NonPositiveSemidefiniteCovariance { pivot: usize, value: f64 },
    NegativePredictiveVariance { query_id: String, value: f64 },
}

impl fmt::Display for AcquisitionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBudget => {
                write!(f, "query count and cost budget must be finite and positive")
            }
            Self::EmptyQueryId { index } => {
                write!(f, "query ID at index {index} must not be empty")
            }
            Self::EmptyItemId { index } => write!(f, "item ID at index {index} must not be empty"),
            Self::SameItem { query_id } => {
                write!(f, "query {query_id} compares an item with itself")
            }
            Self::DuplicateQueryId { query_id } => write!(f, "duplicate query ID {query_id}"),
            Self::InvalidProbability {
                query_id,
                probability,
            } => write!(
                f,
                "query {query_id} has invalid preference probability {probability}"
            ),
            Self::InvalidCost {
                query_id,
                cost_units,
            } => write!(
                f,
                "query {query_id} cost must be finite and positive, got {cost_units}"
            ),
            Self::NonFiniteFeature { query_id, index } => {
                write!(
                    f,
                    "query {query_id} feature difference {index} is not finite"
                )
            }
            Self::CovarianceRequired => write!(
                f,
                "Fisher D-optimal acquisition requires parameter covariance"
            ),
            Self::NonFiniteCovariance { row, column } => {
                write!(f, "covariance entry ({row}, {column}) is not finite")
            }
            Self::AsymmetricCovariance { row, column } => {
                write!(f, "covariance is not symmetric at ({row}, {column})")
            }
            Self::NonPositiveSemidefiniteCovariance { pivot, value } => write!(
                f,
                "covariance is not positive semidefinite at pivot {pivot}: {value}"
            ),
            Self::NegativePredictiveVariance { query_id, value } => write!(
                f,
                "query {query_id} has negative parameter predictive variance {value}"
            ),
        }
    }
}

impl std::error::Error for AcquisitionError {}

/// Select queries greedily under both count and cost budgets.
///
/// For FisherDOptimal, the score is
/// 0.5*ln(1 + p*(1-p)*x' Sigma x) / cost. This is a local Gaussian/Laplace
/// approximation to the increase in parameter log-volume from one logistic
/// comparison. It is not exact posterior expected information gain and is only
/// as reliable as the supplied covariance estimate and feature representation.
///
/// PredictiveEntropy is provided as a simpler uncertainty baseline. Random is
/// a deterministic seeded baseline. All strategies use the same cost budget.
pub fn select_preference_queries(
    candidates: &[PreferenceQueryCandidate],
    budget: AcquisitionBudget,
    strategy: AcquisitionStrategy,
    covariance: Option<&PreferenceCovariance>,
) -> Result<AcquisitionResult, AcquisitionError> {
    if budget.max_queries == 0 || !budget.max_cost_units.is_finite() || budget.max_cost_units <= 0.0
    {
        return Err(AcquisitionError::InvalidBudget);
    }

    if strategy == AcquisitionStrategy::FisherDOptimal && covariance.is_none() {
        return Err(AcquisitionError::CovarianceRequired);
    }
    if strategy == AcquisitionStrategy::FisherDOptimal {
        validate_covariance(covariance.expect("checked above"))?;
    }

    let mut seen = HashSet::new();
    for (index, candidate) in candidates.iter().enumerate() {
        validate_candidate(candidate, index)?;
        if !seen.insert(candidate.query_id.clone()) {
            return Err(AcquisitionError::DuplicateQueryId {
                query_id: candidate.query_id.clone(),
            });
        }
    }

    let mut remaining: Vec<usize> = (0..candidates.len()).collect();
    let mut current_covariance = covariance.copied();
    let mut selected = Vec::new();
    let mut total_cost = 0.0;

    // Re-score after each hypothetical query. FisherDOptimal updates its
    // expected covariance by one rank-one Fisher-information contribution,
    // so later questions are rewarded for covering still-uncertain directions.
    // Entropy and random remain fixed-content baselines.
    while selected.len() < budget.max_queries {
        let mut best: Option<(usize, f64, Option<f64>, u64)> = None;

        for &index in &remaining {
            let candidate = &candidates[index];
            if total_cost + candidate.cost_units > budget.max_cost_units + 1e-12 {
                continue;
            }

            let fisher_gain = if strategy == AcquisitionStrategy::FisherDOptimal {
                Some(fisher_d_optimal_gain(
                    candidate,
                    current_covariance
                        .as_ref()
                        .expect("Fisher covariance is present"),
                )?)
            } else {
                None
            };
            let score = match strategy {
                AcquisitionStrategy::FisherDOptimal => {
                    fisher_gain.unwrap_or(0.0) / candidate.cost_units
                }
                AcquisitionStrategy::PredictiveEntropy => {
                    binary_entropy(candidate.probability_a) / candidate.cost_units
                }
                AcquisitionStrategy::Random { .. } => 0.0,
            };
            let random_key = match strategy {
                AcquisitionStrategy::Random { seed } => {
                    splitmix64(seed ^ stable_hash(&candidate.query_id))
                }
                _ => 0,
            };

            let replace_best = match best {
                None => true,
                Some((best_index, best_score, _, best_random_key)) => {
                    if matches!(strategy, AcquisitionStrategy::Random { .. }) {
                        random_key < best_random_key
                            || (random_key == best_random_key
                                && candidate.query_id < candidates[best_index].query_id)
                    } else {
                        score > best_score
                            || (score == best_score
                                && candidate.query_id < candidates[best_index].query_id)
                    }
                }
            };
            if replace_best {
                best = Some((index, score, fisher_gain, random_key));
            }
        }

        let Some((index, score, fisher_gain, _)) = best else {
            break;
        };
        let candidate = &candidates[index];
        total_cost += candidate.cost_units;
        selected.push(SelectedPreferenceQuery {
            rank: selected.len() + 1,
            query_id: candidate.query_id.clone(),
            item_a_id: candidate.item_a_id.clone(),
            item_b_id: candidate.item_b_id.clone(),
            selection_score: score,
            fisher_gain_nats: fisher_gain,
            cost_units: candidate.cost_units,
        });

        remaining.retain(|&remaining_index| remaining_index != index);
        if strategy == AcquisitionStrategy::FisherDOptimal {
            current_covariance = Some(expected_covariance_after_query(
                current_covariance
                    .as_ref()
                    .expect("Fisher covariance is present"),
                candidate,
            )?);
        }
    }

    Ok(AcquisitionResult {
        strategy,
        selected,
        queries_considered: candidates.len(),
        total_cost_units: total_cost,
        remaining_cost_units: (budget.max_cost_units - total_cost).max(0.0),
    })
}

/// Apply the expected Fisher-information update for a planned binary query.
///
/// This is a greedy batch-design approximation. It uses the model's current
/// p(A wins) and does not branch on the answer that the human will actually
/// give. A truly sequential loop should observe the response, refit the
/// preference model, and re-estimate covariance before the next query.
#[allow(clippy::needless_range_loop)]
fn expected_covariance_after_query(
    covariance: &PreferenceCovariance,
    candidate: &PreferenceQueryCandidate,
) -> Result<PreferenceCovariance, AcquisitionError> {
    let mut sigma_x = [0.0; 4];
    for row in 0..4 {
        for column in 0..4 {
            sigma_x[row] += covariance[row][column] * candidate.feature_difference[column];
        }
    }
    let variance = candidate
        .feature_difference
        .iter()
        .zip(sigma_x.iter())
        .map(|(feature, projected)| feature * projected)
        .sum::<f64>();
    if !variance.is_finite() || variance < -1e-10 {
        return Err(AcquisitionError::NegativePredictiveVariance {
            query_id: candidate.query_id.clone(),
            value: variance,
        });
    }

    let fisher_weight = candidate.probability_a * (1.0 - candidate.probability_a);
    let denominator = 1.0 + fisher_weight * variance.max(0.0);
    let reduction = fisher_weight / denominator;
    let mut updated = [[0.0; 4]; 4];
    for row in 0..4 {
        for column in 0..4 {
            updated[row][column] =
                covariance[row][column] - reduction * sigma_x[row] * sigma_x[column];
        }
    }
    for row in 0..4 {
        for column in (row + 1)..4 {
            let symmetric_value = 0.5 * (updated[row][column] + updated[column][row]);
            updated[row][column] = symmetric_value;
            updated[column][row] = symmetric_value;
        }
    }
    validate_covariance(&updated)?;
    Ok(updated)
}

/// Local Fisher/D-optimal log-volume utility for one logistic comparison.
pub fn fisher_d_optimal_gain(
    candidate: &PreferenceQueryCandidate,
    covariance: &PreferenceCovariance,
) -> Result<f64, AcquisitionError> {
    validate_candidate(candidate, 0)?;
    validate_covariance(covariance)?;
    let variance = quadratic_form(&candidate.feature_difference, covariance);
    if !variance.is_finite() || variance < -1e-10 {
        return Err(AcquisitionError::NegativePredictiveVariance {
            query_id: candidate.query_id.clone(),
            value: variance,
        });
    }
    let variance = variance.max(0.0);
    let fisher_weight = candidate.probability_a * (1.0 - candidate.probability_a);
    Ok(0.5 * (1.0 + fisher_weight * variance).ln())
}

fn validate_candidate(
    candidate: &PreferenceQueryCandidate,
    index: usize,
) -> Result<(), AcquisitionError> {
    if candidate.query_id.trim().is_empty() {
        return Err(AcquisitionError::EmptyQueryId { index });
    }
    if candidate.item_a_id.trim().is_empty() || candidate.item_b_id.trim().is_empty() {
        return Err(AcquisitionError::EmptyItemId { index });
    }
    if candidate.item_a_id == candidate.item_b_id {
        return Err(AcquisitionError::SameItem {
            query_id: candidate.query_id.clone(),
        });
    }
    if !candidate.probability_a.is_finite() || !(0.0..=1.0).contains(&candidate.probability_a) {
        return Err(AcquisitionError::InvalidProbability {
            query_id: candidate.query_id.clone(),
            probability: candidate.probability_a,
        });
    }
    if !candidate.cost_units.is_finite() || candidate.cost_units <= 0.0 {
        return Err(AcquisitionError::InvalidCost {
            query_id: candidate.query_id.clone(),
            cost_units: candidate.cost_units,
        });
    }
    for (index, value) in candidate.feature_difference.iter().enumerate() {
        if !value.is_finite() {
            return Err(AcquisitionError::NonFiniteFeature {
                query_id: candidate.query_id.clone(),
                index,
            });
        }
    }
    Ok(())
}

/// One historical pairwise observation used to estimate the local logistic
/// Hessian. The feature difference is x_A - x_B; confidence_weight is a
/// non-negative reliability weight supplied by the evaluator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreferenceCovarianceObservation {
    pub feature_difference: [f64; 4],
    pub confidence_weight: f64,
}

/// Estimate a Laplace/Fisher covariance for the four preference coefficients.
///
/// The precision matrix is prior_precision*I + sum(confidence*p*(1-p)*x*x^T),
/// where p is the current logistic probability from weights and x is the
/// centered feature difference. The returned matrix is the inverse precision.
/// This is a local approximation, not a full posterior over arbitrary taste
/// functions. For an empty observation set it returns I/prior_precision.
#[allow(clippy::needless_range_loop)]
pub fn estimate_preference_covariance(
    weights: &[f64; 4],
    observations: &[PreferenceCovarianceObservation],
    prior_precision: f64,
) -> Result<PreferenceCovariance, CovarianceEstimationError> {
    if !prior_precision.is_finite() || prior_precision <= 0.0 {
        return Err(CovarianceEstimationError::InvalidPriorPrecision(
            prior_precision,
        ));
    }
    for (index, weight) in weights.iter().enumerate() {
        if !weight.is_finite() {
            return Err(CovarianceEstimationError::NonFiniteWeight { index });
        }
    }

    let mut precision = [[0.0; 4]; 4];
    for (index, row) in precision.iter_mut().enumerate() {
        row[index] = prior_precision;
    }

    for (observation_index, observation) in observations.iter().enumerate() {
        if !observation.confidence_weight.is_finite() || observation.confidence_weight < 0.0 {
            return Err(CovarianceEstimationError::InvalidConfidence {
                observation_index,
                value: observation.confidence_weight,
            });
        }
        for (feature_index, value) in observation.feature_difference.iter().enumerate() {
            if !value.is_finite() {
                return Err(CovarianceEstimationError::NonFiniteFeature {
                    observation_index,
                    feature_index,
                });
            }
        }
        let logit = weights
            .iter()
            .zip(observation.feature_difference)
            .map(|(weight, feature)| weight * feature)
            .sum::<f64>()
            .clamp(-30.0, 30.0);
        let probability = 1.0 / (1.0 + (-logit).exp());
        let fisher_weight = observation.confidence_weight * probability * (1.0 - probability);
        for row in 0..4 {
            for column in 0..4 {
                precision[row][column] += fisher_weight
                    * observation.feature_difference[row]
                    * observation.feature_difference[column];
            }
        }
    }

    invert_matrix_4x4(precision)
}

#[derive(Debug, Clone, PartialEq)]
pub enum CovarianceEstimationError {
    InvalidPriorPrecision(f64),
    NonFiniteWeight {
        index: usize,
    },
    InvalidConfidence {
        observation_index: usize,
        value: f64,
    },
    NonFiniteFeature {
        observation_index: usize,
        feature_index: usize,
    },
    SingularPrecisionMatrix {
        pivot: usize,
    },
}

impl fmt::Display for CovarianceEstimationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPriorPrecision(value) => {
                write!(
                    f,
                    "prior precision must be finite and positive, got {value}"
                )
            }
            Self::NonFiniteWeight { index } => write!(f, "preference weight {index} is not finite"),
            Self::InvalidConfidence {
                observation_index,
                value,
            } => write!(
                f,
                "confidence weight for observation {observation_index} must be finite and non-negative, got {value}"
            ),
            Self::NonFiniteFeature {
                observation_index,
                feature_index,
            } => write!(
                f,
                "feature {feature_index} for observation {observation_index} is not finite"
            ),
            Self::SingularPrecisionMatrix { pivot } => {
                write!(f, "precision matrix is singular at pivot {pivot}")
            }
        }
    }
}

impl std::error::Error for CovarianceEstimationError {}

#[allow(clippy::needless_range_loop)]
fn invert_matrix_4x4(
    matrix: [[f64; 4]; 4],
) -> Result<PreferenceCovariance, CovarianceEstimationError> {
    let mut left = matrix;
    let mut right = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    for pivot_column in 0..4 {
        let mut pivot_row = pivot_column;
        for candidate_row in (pivot_column + 1)..4 {
            if left[candidate_row][pivot_column].abs() > left[pivot_row][pivot_column].abs() {
                pivot_row = candidate_row;
            }
        }
        if left[pivot_row][pivot_column].abs() < 1e-14 {
            return Err(CovarianceEstimationError::SingularPrecisionMatrix {
                pivot: pivot_column,
            });
        }
        if pivot_row != pivot_column {
            left.swap(pivot_row, pivot_column);
            right.swap(pivot_row, pivot_column);
        }

        let pivot = left[pivot_column][pivot_column];
        for column in 0..4 {
            left[pivot_column][column] /= pivot;
            right[pivot_column][column] /= pivot;
        }
        for row in 0..4 {
            if row == pivot_column {
                continue;
            }
            let factor = left[row][pivot_column];
            for column in 0..4 {
                left[row][column] -= factor * left[pivot_column][column];
                right[row][column] -= factor * right[pivot_column][column];
            }
        }
    }

    let mut symmetric = [[0.0; 4]; 4];
    for row in 0..4 {
        for column in 0..4 {
            symmetric[row][column] = 0.5 * (right[row][column] + right[column][row]);
        }
    }
    Ok(symmetric)
}

#[allow(clippy::needless_range_loop)]
fn validate_covariance(matrix: &PreferenceCovariance) -> Result<(), AcquisitionError> {
    for row in 0..4 {
        for column in 0..4 {
            if !matrix[row][column].is_finite() {
                return Err(AcquisitionError::NonFiniteCovariance { row, column });
            }
            if (matrix[row][column] - matrix[column][row]).abs() > 1e-10 {
                return Err(AcquisitionError::AsymmetricCovariance { row, column });
            }
        }
    }

    // Cholesky-like positive-semidefinite check that also supports zero
    // eigenvalues (a singular covariance can be legitimate).
    let mut lower = [[0.0; 4]; 4];
    for row in 0..4 {
        for column in 0..=row {
            let mut value = matrix[row][column];
            for inner in 0..column {
                value -= lower[row][inner] * lower[column][inner];
            }
            if row == column {
                if value < -1e-10 {
                    return Err(AcquisitionError::NonPositiveSemidefiniteCovariance {
                        pivot: row,
                        value,
                    });
                }
                lower[row][column] = value.max(0.0).sqrt();
            } else if lower[column][column] > 1e-10 {
                lower[row][column] = value / lower[column][column];
            } else if value.abs() > 1e-10 {
                return Err(AcquisitionError::NonPositiveSemidefiniteCovariance {
                    pivot: column,
                    value,
                });
            }
        }
    }
    Ok(())
}

#[allow(clippy::needless_range_loop)]
fn quadratic_form(vector: &[f64; 4], matrix: &PreferenceCovariance) -> f64 {
    let mut result = 0.0;
    for row in 0..4 {
        for column in 0..4 {
            result += vector[row] * matrix[row][column] * vector[column];
        }
    }
    result
}

fn binary_entropy(probability: f64) -> f64 {
    if probability <= 0.0 || probability >= 1.0 {
        return 0.0;
    }
    -probability * probability.ln() - (1.0 - probability) * (1.0 - probability).ln()
}

fn stable_hash(value: &str) -> u64 {
    let mut hash = 0xcbf29ce484222325_u64;
    for byte in value.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e3779b97f4a7c15);
    let mut result = value;
    result = (result ^ (result >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    result = (result ^ (result >> 27)).wrapping_mul(0x94d049bb133111eb);
    result ^ (result >> 31)
}

/// One candidate comparison with an evaluator-held answer for offline replay.
/// The selection policy receives only item features, cost and its current
/// prediction. observed_choice is read only after the query is selected.
#[derive(Debug, Clone, PartialEq)]
pub struct ActivePreferenceCandidate {
    pub query_id: String,
    pub item_a_id: String,
    pub item_b_id: String,
    pub item_a: AestheticScore,
    pub item_b: AestheticScore,
    pub observed_choice: PairwiseChoice,
    pub confidence: f32,
    pub cost_units: f64,
}

/// Disjoint held-out pair for evaluating a target participant after each query.
#[derive(Debug, Clone, PartialEq)]
pub struct ActivePreferenceHeldOutPair {
    pub query_id: String,
    pub item_a_id: String,
    pub item_b_id: String,
    pub item_a: AestheticScore,
    pub item_b: AestheticScore,
    pub observed_choice: PairwiseChoice,
}

/// Sequential active-preference session limits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActivePreferenceSessionConfig {
    pub max_queries: usize,
    pub max_cost_units: f64,
    pub prior_precision: f64,
}

/// Held-out performance after one acquisition step.
#[derive(Debug, Clone, PartialEq)]
pub struct ActivePreferenceCheckpoint {
    pub queries_asked: usize,
    pub cost_used: f64,
    pub held_out_metrics: PairwiseMetrics,
}

/// Complete replayable acquisition trace for one target participant.
#[derive(Debug, Clone, PartialEq)]
pub struct ActivePreferenceSessionResult {
    pub strategy: AcquisitionStrategy,
    pub selected_queries: Vec<SelectedPreferenceQuery>,
    /// Includes the unadapted population-prior checkpoint at queries_asked=0.
    pub checkpoints: Vec<ActivePreferenceCheckpoint>,
    pub total_cost_units: f64,
    pub remaining_cost_units: f64,
    pub final_weights: [f32; 4],
}

/// Validation or evaluation failure in an offline active-preference session.
#[derive(Debug, Clone, PartialEq)]
pub enum ActivePreferenceSessionError {
    EmptyRaterId,
    EmptyCandidates,
    EmptyHeldOut,
    InvalidBudget,
    EmptyQueryId { query_id: String },
    EmptyItemId { query_id: String },
    SameItem { query_id: String },
    DuplicateQueryId { query_id: String },
    CandidateHeldOutOverlap { query_id: String },
    InvalidCost { query_id: String, cost_units: f64 },
    InvalidConfidence { query_id: String, confidence: f32 },
    InvalidScore(TasteModelAdapterError),
    Covariance(CovarianceEstimationError),
    Acquisition(AcquisitionError),
    Scoring(PairwiseScoringError),
}

impl fmt::Display for ActivePreferenceSessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyRaterId => write!(f, "target rater ID must not be empty"),
            Self::EmptyCandidates => write!(f, "at least one acquisition candidate is required"),
            Self::EmptyHeldOut => write!(f, "at least one held-out comparison is required"),
            Self::InvalidBudget => write!(f, "active preference session budget is invalid"),
            Self::EmptyQueryId { query_id } => write!(f, "query ID must not be empty: {query_id}"),
            Self::EmptyItemId { query_id } => write!(f, "query {query_id} has an empty item ID"),
            Self::SameItem { query_id } => {
                write!(f, "query {query_id} compares an item with itself")
            }
            Self::DuplicateQueryId { query_id } => write!(f, "duplicate query ID {query_id}"),
            Self::CandidateHeldOutOverlap { query_id } => {
                write!(
                    f,
                    "query {query_id} appears in both acquisition and held-out sets"
                )
            }
            Self::InvalidCost {
                query_id,
                cost_units,
            } => {
                write!(f, "query {query_id} has invalid cost {cost_units}")
            }
            Self::InvalidConfidence {
                query_id,
                confidence,
            } => {
                write!(f, "query {query_id} has invalid confidence {confidence}")
            }
            Self::InvalidScore(error) => write!(f, "invalid aesthetic score: {error}"),
            Self::Covariance(error) => write!(f, "preference covariance failed: {error}"),
            Self::Acquisition(error) => write!(f, "query acquisition failed: {error}"),
            Self::Scoring(error) => write!(f, "held-out scoring failed: {error}"),
        }
    }
}

impl std::error::Error for ActivePreferenceSessionError {}

impl From<TasteModelAdapterError> for ActivePreferenceSessionError {
    fn from(value: TasteModelAdapterError) -> Self {
        Self::InvalidScore(value)
    }
}

impl From<CovarianceEstimationError> for ActivePreferenceSessionError {
    fn from(value: CovarianceEstimationError) -> Self {
        Self::Covariance(value)
    }
}

impl From<AcquisitionError> for ActivePreferenceSessionError {
    fn from(value: AcquisitionError) -> Self {
        Self::Acquisition(value)
    }
}

impl From<PairwiseScoringError> for ActivePreferenceSessionError {
    fn from(value: PairwiseScoringError) -> Self {
        Self::Scoring(value)
    }
}

/// Run a sequential active-preference replay for one participant.
///
/// initial_model may be a population TasteModel trained on a disjoint cohort.
/// Candidate answers remain evaluator-side until a query has been selected.
/// After every answer, the participant adapter is updated and the held-out
/// set is rescored. Held-out labels are never passed to acquisition or training.
///
/// This is an offline benchmark/replay harness; a live interface should obtain
/// the selected answer from the participant and invoke the same update step.
pub fn run_active_preference_session(
    initial_model: &TasteModelPairwiseAdapter,
    target_rater_id: &str,
    candidates: &[ActivePreferenceCandidate],
    held_out: &[ActivePreferenceHeldOutPair],
    config: ActivePreferenceSessionConfig,
    strategy: AcquisitionStrategy,
) -> Result<ActivePreferenceSessionResult, ActivePreferenceSessionError> {
    if target_rater_id.trim().is_empty() {
        return Err(ActivePreferenceSessionError::EmptyRaterId);
    }
    if candidates.is_empty() {
        return Err(ActivePreferenceSessionError::EmptyCandidates);
    }
    if held_out.is_empty() {
        return Err(ActivePreferenceSessionError::EmptyHeldOut);
    }
    if config.max_queries == 0
        || !config.max_cost_units.is_finite()
        || config.max_cost_units <= 0.0
        || !config.prior_precision.is_finite()
        || config.prior_precision <= 0.0
    {
        return Err(ActivePreferenceSessionError::InvalidBudget);
    }

    let mut all_query_ids = HashSet::new();
    for candidate in candidates {
        validate_active_pair(
            &candidate.query_id,
            &candidate.item_a_id,
            &candidate.item_b_id,
            &candidate.item_a,
            &candidate.item_b,
        )?;
        if !candidate.cost_units.is_finite() || candidate.cost_units <= 0.0 {
            return Err(ActivePreferenceSessionError::InvalidCost {
                query_id: candidate.query_id.clone(),
                cost_units: candidate.cost_units,
            });
        }
        if !candidate.confidence.is_finite() || !(0.0..=1.0).contains(&candidate.confidence) {
            return Err(ActivePreferenceSessionError::InvalidConfidence {
                query_id: candidate.query_id.clone(),
                confidence: candidate.confidence,
            });
        }
        if !all_query_ids.insert(candidate.query_id.clone()) {
            return Err(ActivePreferenceSessionError::DuplicateQueryId {
                query_id: candidate.query_id.clone(),
            });
        }
    }

    let mut held_out_ids = HashSet::new();
    for pair in held_out {
        validate_active_pair(
            &pair.query_id,
            &pair.item_a_id,
            &pair.item_b_id,
            &pair.item_a,
            &pair.item_b,
        )?;
        if !held_out_ids.insert(pair.query_id.clone()) {
            return Err(ActivePreferenceSessionError::DuplicateQueryId {
                query_id: pair.query_id.clone(),
            });
        }
        if all_query_ids.contains(&pair.query_id) {
            return Err(ActivePreferenceSessionError::CandidateHeldOutOverlap {
                query_id: pair.query_id.clone(),
            });
        }
    }

    let mut model = initial_model.clone();
    let mut selected_ids = HashSet::new();
    let mut selected_queries = Vec::new();
    let mut checkpoints = Vec::new();
    let mut total_cost = 0.0;

    checkpoints.push(ActivePreferenceCheckpoint {
        queries_asked: 0,
        cost_used: 0.0,
        held_out_metrics: score_active_preference_holdout(&model, target_rater_id, held_out)?,
    });

    while selected_queries.len() < config.max_queries {
        let remaining_budget = config.max_cost_units - total_cost;
        if remaining_budget <= 1e-12 {
            break;
        }

        let mut available = Vec::new();
        for candidate in candidates {
            if selected_ids.contains(&candidate.query_id) {
                continue;
            }
            let prediction =
                model.predict(&candidate.query_id, &candidate.item_a, &candidate.item_b)?;
            available.push(PreferenceQueryCandidate {
                query_id: candidate.query_id.clone(),
                item_a_id: candidate.item_a_id.clone(),
                item_b_id: candidate.item_b_id.clone(),
                probability_a: prediction.probability_a,
                feature_difference: aesthetic_feature_difference(
                    &candidate.item_a,
                    &candidate.item_b,
                ),
                cost_units: candidate.cost_units,
            });
        }
        if available.is_empty() {
            break;
        }

        let covariance = if strategy == AcquisitionStrategy::FisherDOptimal {
            Some(model.estimate_covariance(config.prior_precision)?)
        } else {
            None
        };
        let acquisition = select_preference_queries(
            &available,
            AcquisitionBudget {
                max_queries: 1,
                max_cost_units: remaining_budget,
            },
            strategy,
            covariance.as_ref(),
        )?;
        let Some(mut selected) = acquisition.selected.into_iter().next() else {
            break;
        };

        let chosen = candidates
            .iter()
            .find(|candidate| candidate.query_id == selected.query_id)
            .ok_or_else(|| ActivePreferenceSessionError::DuplicateQueryId {
                query_id: selected.query_id.clone(),
            })?;

        // This is the first point where the evaluator-side response is read.
        model.train_pairwise(
            &chosen.item_a,
            &chosen.item_b,
            chosen.observed_choice,
            chosen.confidence,
            PreferenceSource::Human,
        )?;
        selected_ids.insert(chosen.query_id.clone());
        total_cost += chosen.cost_units;
        selected.rank = selected_queries.len() + 1;
        selected_queries.push(selected);

        checkpoints.push(ActivePreferenceCheckpoint {
            queries_asked: selected_queries.len(),
            cost_used: total_cost,
            held_out_metrics: score_active_preference_holdout(&model, target_rater_id, held_out)?,
        });
    }

    Ok(ActivePreferenceSessionResult {
        strategy,
        selected_queries,
        checkpoints,
        total_cost_units: total_cost,
        remaining_cost_units: (config.max_cost_units - total_cost).max(0.0),
        final_weights: *model.weights(),
    })
}

fn validate_active_pair(
    query_id: &str,
    item_a_id: &str,
    item_b_id: &str,
    item_a: &AestheticScore,
    item_b: &AestheticScore,
) -> Result<(), ActivePreferenceSessionError> {
    if query_id.trim().is_empty() {
        return Err(ActivePreferenceSessionError::EmptyQueryId {
            query_id: query_id.to_owned(),
        });
    }
    if item_a_id.trim().is_empty() || item_b_id.trim().is_empty() {
        return Err(ActivePreferenceSessionError::EmptyItemId {
            query_id: query_id.to_owned(),
        });
    }
    if item_a_id == item_b_id {
        return Err(ActivePreferenceSessionError::SameItem {
            query_id: query_id.to_owned(),
        });
    }
    validate_aesthetic_score(item_a, "item A")?;
    validate_aesthetic_score(item_b, "item B")?;
    Ok(())
}

fn aesthetic_feature_difference(item_a: &AestheticScore, item_b: &AestheticScore) -> [f64; 4] {
    [
        f64::from(item_a.order - item_b.order),
        f64::from(item_a.complexity - item_b.complexity),
        f64::from(item_a.harmony - item_b.harmony),
        f64::from(item_a.birkhoff - item_b.birkhoff),
    ]
}

fn score_active_preference_holdout(
    model: &TasteModelPairwiseAdapter,
    rater_id: &str,
    held_out: &[ActivePreferenceHeldOutPair],
) -> Result<PairwiseMetrics, ActivePreferenceSessionError> {
    let ratings: Vec<PairwiseRating> = held_out
        .iter()
        .map(|pair| PairwiseRating {
            query_id: pair.query_id.clone(),
            rater_id: rater_id.to_owned(),
            choice: pair.observed_choice,
        })
        .collect();
    let mut predictions = Vec::with_capacity(held_out.len());
    for pair in held_out {
        let prediction = model.predict(&pair.query_id, &pair.item_a, &pair.item_b)?;
        predictions.push(PersonalizedPairwisePrediction {
            query_id: pair.query_id.clone(),
            rater_id: rater_id.to_owned(),
            probability_a: prediction.probability_a,
        });
    }
    Ok(score_pairwise_personalized(&ratings, &predictions)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rating(query: &str, rater: &str, choice: PairwiseChoice) -> PairwiseRating {
        PairwiseRating {
            query_id: query.to_owned(),
            rater_id: rater.to_owned(),
            choice,
        }
    }

    fn candidate(
        query_id: &str,
        probability_a: f64,
        feature_difference: [f64; 4],
        cost_units: f64,
    ) -> PreferenceQueryCandidate {
        PreferenceQueryCandidate {
            query_id: query_id.to_owned(),
            item_a_id: format!("{query_id}-a"),
            item_b_id: format!("{query_id}-b"),
            probability_a,
            feature_difference,
            cost_units,
        }
    }

    fn identity_covariance() -> PreferenceCovariance {
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    }

    fn trained_multiway_model() -> MultiwayPreferenceModel {
        let mut model = MultiwayPreferenceModel::new(MultiwayPreferenceConfig {
            learning_rate: 0.05,
            l2: 1e-3,
        })
        .unwrap();
        let high = AestheticScore::uniform(0.9);
        let low = AestheticScore::uniform(0.1);
        let balanced = AestheticScore::uniform(0.8);
        let sparse = AestheticScore::uniform(0.1);

        for _ in 0..400 {
            model
                .train_pairwise(
                    &high,
                    &low,
                    MultiwayPairwiseResponse::PreferA,
                    1.0,
                    1.0,
                    PreferenceSource::Human,
                )
                .unwrap();
            model
                .train_pairwise(
                    &low,
                    &high,
                    MultiwayPairwiseResponse::PreferB,
                    1.0,
                    1.0,
                    PreferenceSource::Human,
                )
                .unwrap();
            model
                .train_pairwise(
                    &balanced,
                    &balanced,
                    MultiwayPairwiseResponse::Tie,
                    1.0,
                    1.0,
                    PreferenceSource::Human,
                )
                .unwrap();
            model
                .train_pairwise(
                    &sparse,
                    &sparse,
                    MultiwayPairwiseResponse::Neither,
                    1.0,
                    1.0,
                    PreferenceSource::Human,
                )
                .unwrap();
            model
                .train_pairwise(
                    &high,
                    &low,
                    MultiwayPairwiseResponse::InsufficientContext,
                    0.0,
                    1.0,
                    PreferenceSource::Human,
                )
                .unwrap();
        }
        model
    }

    fn assert_probability_distribution(probabilities: &[f64; 5]) {
        assert!(
            probabilities
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0)
        );
        assert!((probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    fn multiway_candidate(
        query_id: &str,
        item_a: f32,
        item_b: f32,
        context_completeness: f64,
        cost_units: f64,
    ) -> MultiwayPreferenceQueryCandidate {
        MultiwayPreferenceQueryCandidate {
            query_id: query_id.to_owned(),
            item_a_id: format!("{query_id}-a"),
            item_b_id: format!("{query_id}-b"),
            item_a: AestheticScore::uniform(item_a),
            item_b: AestheticScore::uniform(item_b),
            context_completeness,
            cost_units,
        }
    }

    fn active_multiway_candidate(
        query_id: &str,
        item_a_id: &str,
        item_b_id: &str,
        item_a: f32,
        item_b: f32,
        context_completeness: f64,
        observed_response: MultiwayPairwiseResponse,
    ) -> ActiveMultiwayPreferenceCandidate {
        ActiveMultiwayPreferenceCandidate {
            query_id: query_id.to_owned(),
            item_a_id: item_a_id.to_owned(),
            item_b_id: item_b_id.to_owned(),
            item_a: AestheticScore::uniform(item_a),
            item_b: AestheticScore::uniform(item_b),
            context_completeness,
            observed_response,
            confidence: 1.0,
            cost_units: 1.0,
        }
    }

    fn active_multiway_holdout(
        query_id: &str,
        item_a_id: &str,
        item_b_id: &str,
        item_a: f32,
        item_b: f32,
        context_completeness: f64,
        observed_response: MultiwayPairwiseResponse,
    ) -> ActiveMultiwayPreferenceHeldOutPair {
        ActiveMultiwayPreferenceHeldOutPair {
            query_id: query_id.to_owned(),
            item_a_id: item_a_id.to_owned(),
            item_b_id: item_b_id.to_owned(),
            item_a: AestheticScore::uniform(item_a),
            item_b: AestheticScore::uniform(item_b),
            context_completeness,
            observed_response,
        }
    }

    #[test]
    fn multiway_entropy_selector_prefers_ambiguous_context_per_cost() {
        let model = trained_multiway_model();
        let candidates = vec![
            multiway_candidate("confident", 0.9, 0.1, 1.0, 1.0),
            multiway_candidate("ambiguous", 0.9, 0.1, 0.5, 1.0),
            multiway_candidate("neither", 0.1, 0.1, 1.0, 1.0),
        ];
        let result = select_multiway_preference_queries(
            &model,
            &candidates,
            MultiwayAcquisitionBudget {
                max_queries: 1,
                max_cost_units: 1.0,
            },
            MultiwayAcquisitionStrategy::PredictiveEntropyPerCost,
        )
        .unwrap();
        assert_eq!(result.selected[0].query_id, "ambiguous");
        assert!(result.selected[0].response_entropy_nats > 0.5);
        assert_probability_distribution(&result.selected[0].response_probabilities);
    }

    #[test]
    fn multiway_entropy_selector_accounts_for_query_cost_and_limits() {
        let model = trained_multiway_model();
        let candidates = vec![
            multiway_candidate("ambiguous-expensive", 0.9, 0.1, 0.5, 2.0),
            multiway_candidate("clear-cheap", 0.9, 0.1, 1.0, 0.25),
            multiway_candidate("tie-cheap", 0.8, 0.8, 1.0, 0.25),
        ];
        let result = select_multiway_preference_queries(
            &model,
            &candidates,
            MultiwayAcquisitionBudget {
                max_queries: 2,
                max_cost_units: 0.5,
            },
            MultiwayAcquisitionStrategy::PredictiveEntropyPerCost,
        )
        .unwrap();
        assert_eq!(result.selected.len(), 2);
        assert!(result.total_cost_units <= 0.5 + 1e-12);
        assert!(result.remaining_cost_units >= 0.0);
        assert!(
            result
                .selected
                .iter()
                .all(|query| query.selection_score.is_finite())
        );
    }

    #[test]
    fn multiway_random_selector_is_reproducible() {
        let model = trained_multiway_model();
        let candidates = vec![
            multiway_candidate("q1", 0.9, 0.1, 1.0, 1.0),
            multiway_candidate("q2", 0.1, 0.1, 1.0, 1.0),
            multiway_candidate("q3", 0.9, 0.1, 0.5, 1.0),
        ];
        let budget = MultiwayAcquisitionBudget {
            max_queries: 3,
            max_cost_units: 3.0,
        };
        let first = select_multiway_preference_queries(
            &model,
            &candidates,
            budget,
            MultiwayAcquisitionStrategy::Random { seed: 2026 },
        )
        .unwrap();
        let second = select_multiway_preference_queries(
            &model,
            &candidates,
            budget,
            MultiwayAcquisitionStrategy::Random { seed: 2026 },
        )
        .unwrap();
        assert_eq!(
            first
                .selected
                .iter()
                .map(|query| &query.query_id)
                .collect::<Vec<_>>(),
            second
                .selected
                .iter()
                .map(|query| &query.query_id)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn multiway_selector_rejects_invalid_candidates_and_budgets() {
        let model = trained_multiway_model();
        let valid = multiway_candidate("valid", 0.9, 0.1, 1.0, 1.0);
        assert!(matches!(
            select_multiway_preference_queries(
                &model,
                &[valid.clone(), valid],
                MultiwayAcquisitionBudget {
                    max_queries: 1,
                    max_cost_units: 1.0,
                },
                MultiwayAcquisitionStrategy::PredictiveEntropyPerCost,
            ),
            Err(MultiwayAcquisitionError::DuplicateQueryId { .. })
        ));

        let invalid_context = multiway_candidate("invalid-context", 0.9, 0.1, 1.2, 1.0);
        assert!(matches!(
            select_multiway_preference_queries(
                &model,
                &[invalid_context],
                MultiwayAcquisitionBudget {
                    max_queries: 1,
                    max_cost_units: 1.0,
                },
                MultiwayAcquisitionStrategy::PredictiveEntropyPerCost,
            ),
            Err(MultiwayAcquisitionError::Model(
                MultiwayModelError::InvalidContextCompleteness(_)
            ))
        ));

        assert!(matches!(
            select_multiway_preference_queries(
                &model,
                &[],
                MultiwayAcquisitionBudget {
                    max_queries: 0,
                    max_cost_units: 0.0,
                },
                MultiwayAcquisitionStrategy::Random { seed: 1 },
            ),
            Err(MultiwayAcquisitionError::InvalidBudget)
        ));
    }

    #[test]
    fn sequential_multiway_session_records_zero_to_n_checkpoints_and_clones_prior() {
        let initial = trained_multiway_model();
        let initial_examples = initial.examples_seen();
        let candidates = vec![
            active_multiway_candidate(
                "q-a",
                "a1",
                "a2",
                0.9,
                0.1,
                1.0,
                MultiwayPairwiseResponse::PreferA,
            ),
            active_multiway_candidate(
                "q-b",
                "b1",
                "b2",
                0.1,
                0.9,
                1.0,
                MultiwayPairwiseResponse::PreferB,
            ),
            active_multiway_candidate(
                "q-tie",
                "t1",
                "t2",
                0.8,
                0.8,
                1.0,
                MultiwayPairwiseResponse::Tie,
            ),
        ];
        let held_out = vec![
            active_multiway_holdout(
                "h-a",
                "h1",
                "h2",
                0.9,
                0.1,
                1.0,
                MultiwayPairwiseResponse::PreferA,
            ),
            active_multiway_holdout(
                "h-tie",
                "h3",
                "h4",
                0.8,
                0.8,
                1.0,
                MultiwayPairwiseResponse::Tie,
            ),
        ];
        let result = run_active_multiway_preference_session(
            &initial,
            "target-listener",
            &candidates,
            &held_out,
            ActiveMultiwayPreferenceSessionConfig {
                max_queries: 2,
                max_cost_units: 2.0,
            },
            MultiwayAcquisitionStrategy::PredictiveEntropyPerCost,
        )
        .unwrap();

        assert_eq!(result.selected_queries.len(), 2);
        assert_eq!(
            result
                .checkpoints
                .iter()
                .map(|checkpoint| checkpoint.queries_asked)
                .collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert_eq!(result.final_examples_seen, initial_examples + 2);
        assert_eq!(initial.examples_seen(), initial_examples);
        assert_eq!(result.total_cost_units, 2.0);
        assert!(
            result
                .checkpoints
                .iter()
                .all(|checkpoint| checkpoint.held_out_metrics.responses == 2)
        );
    }

    #[test]
    fn multiway_holdout_labels_cannot_change_acquisition_order() {
        let initial = trained_multiway_model();
        let candidates = vec![
            active_multiway_candidate(
                "q-a",
                "a1",
                "a2",
                0.9,
                0.1,
                1.0,
                MultiwayPairwiseResponse::PreferA,
            ),
            active_multiway_candidate(
                "q-b",
                "b1",
                "b2",
                0.1,
                0.9,
                1.0,
                MultiwayPairwiseResponse::PreferB,
            ),
            active_multiway_candidate(
                "q-tie",
                "t1",
                "t2",
                0.8,
                0.8,
                1.0,
                MultiwayPairwiseResponse::Tie,
            ),
        ];
        let held_out_a = vec![active_multiway_holdout(
            "held-out",
            "h1",
            "h2",
            0.9,
            0.1,
            1.0,
            MultiwayPairwiseResponse::PreferA,
        )];
        let held_out_b = vec![active_multiway_holdout(
            "held-out",
            "h1",
            "h2",
            0.9,
            0.1,
            1.0,
            MultiwayPairwiseResponse::Neither,
        )];
        let config = ActiveMultiwayPreferenceSessionConfig {
            max_queries: 2,
            max_cost_units: 2.0,
        };

        let first = run_active_multiway_preference_session(
            &initial,
            "target-listener",
            &candidates,
            &held_out_a,
            config,
            MultiwayAcquisitionStrategy::PredictiveEntropyPerCost,
        )
        .unwrap();
        let second = run_active_multiway_preference_session(
            &initial,
            "target-listener",
            &candidates,
            &held_out_b,
            config,
            MultiwayAcquisitionStrategy::PredictiveEntropyPerCost,
        )
        .unwrap();

        assert_eq!(
            first
                .selected_queries
                .iter()
                .map(|query| &query.query_id)
                .collect::<Vec<_>>(),
            second
                .selected_queries
                .iter()
                .map(|query| &query.query_id)
                .collect::<Vec<_>>()
        );
        assert_ne!(
            first.checkpoints[0].held_out_metrics.brier_score,
            second.checkpoints[0].held_out_metrics.brier_score
        );
    }

    #[test]
    fn multiway_candidate_answers_cannot_change_first_selected_question() {
        let initial = trained_multiway_model();
        let base = vec![
            active_multiway_candidate(
                "q-a",
                "a1",
                "a2",
                0.9,
                0.1,
                0.5,
                MultiwayPairwiseResponse::PreferA,
            ),
            active_multiway_candidate(
                "q-b",
                "b1",
                "b2",
                0.8,
                0.8,
                1.0,
                MultiwayPairwiseResponse::Tie,
            ),
        ];
        let mut changed = base.clone();
        changed[0].observed_response = MultiwayPairwiseResponse::Neither;
        changed[1].observed_response = MultiwayPairwiseResponse::PreferB;
        let held_out = vec![active_multiway_holdout(
            "holdout",
            "h1",
            "h2",
            0.1,
            0.1,
            1.0,
            MultiwayPairwiseResponse::Neither,
        )];
        let config = ActiveMultiwayPreferenceSessionConfig {
            max_queries: 1,
            max_cost_units: 1.0,
        };
        let first = run_active_multiway_preference_session(
            &initial,
            "target-listener",
            &base,
            &held_out,
            config,
            MultiwayAcquisitionStrategy::PredictiveEntropyPerCost,
        )
        .unwrap();
        let second = run_active_multiway_preference_session(
            &initial,
            "target-listener",
            &changed,
            &held_out,
            config,
            MultiwayAcquisitionStrategy::PredictiveEntropyPerCost,
        )
        .unwrap();
        assert_eq!(
            first.selected_queries[0].query_id,
            second.selected_queries[0].query_id
        );
    }

    #[test]
    fn multiway_session_rejects_reversed_candidate_holdout_pair_overlap() {
        let initial = trained_multiway_model();
        let candidates = vec![active_multiway_candidate(
            "q-a",
            "item-a",
            "item-b",
            0.9,
            0.1,
            1.0,
            MultiwayPairwiseResponse::PreferA,
        )];
        let held_out = vec![active_multiway_holdout(
            "held",
            "item-b",
            "item-a",
            0.1,
            0.9,
            1.0,
            MultiwayPairwiseResponse::PreferB,
        )];
        assert!(matches!(
            run_active_multiway_preference_session(
                &initial,
                "target-listener",
                &candidates,
                &held_out,
                ActiveMultiwayPreferenceSessionConfig {
                    max_queries: 1,
                    max_cost_units: 1.0,
                },
                MultiwayAcquisitionStrategy::PredictiveEntropyPerCost,
            ),
            Err(ActiveMultiwayPreferenceSessionError::CandidateHeldOutPairOverlap { .. })
        ));
    }

    #[test]
    fn multiway_session_respects_interaction_cost_and_rejects_bad_confidence() {
        let initial = trained_multiway_model();
        let candidates = vec![
            active_multiway_candidate(
                "q-a",
                "a1",
                "a2",
                0.9,
                0.1,
                1.0,
                MultiwayPairwiseResponse::PreferA,
            ),
            active_multiway_candidate(
                "q-b",
                "b1",
                "b2",
                0.1,
                0.9,
                1.0,
                MultiwayPairwiseResponse::PreferB,
            ),
        ];
        let held_out = vec![active_multiway_holdout(
            "holdout",
            "h1",
            "h2",
            0.9,
            0.1,
            1.0,
            MultiwayPairwiseResponse::PreferA,
        )];
        let result = run_active_multiway_preference_session(
            &initial,
            "target-listener",
            &candidates,
            &held_out,
            ActiveMultiwayPreferenceSessionConfig {
                max_queries: 2,
                max_cost_units: 1.5,
            },
            MultiwayAcquisitionStrategy::Random { seed: 5 },
        )
        .unwrap();
        assert_eq!(result.selected_queries.len(), 1);
        assert_eq!(result.total_cost_units, 1.0);
        assert_eq!(result.remaining_cost_units, 0.5);

        let mut invalid = candidates.clone();
        invalid[0].confidence = f64::NAN;
        assert!(matches!(
            run_active_multiway_preference_session(
                &initial,
                "target-listener",
                &invalid,
                &held_out,
                ActiveMultiwayPreferenceSessionConfig {
                    max_queries: 1,
                    max_cost_units: 1.0,
                },
                MultiwayAcquisitionStrategy::Random { seed: 5 },
            ),
            Err(ActiveMultiwayPreferenceSessionError::InvalidConfidence { .. })
        ));
    }

    #[test]
    fn multiway_model_is_exactly_equivariant_to_swapping_a_and_b() {
        let model = trained_multiway_model();
        let item_a = AestheticScore::uniform(0.9);
        let item_b = AestheticScore::uniform(0.2);
        let forward = model.predict("swap-query", &item_a, &item_b, 0.85).unwrap();
        let reverse = model.predict("swap-query", &item_b, &item_a, 0.85).unwrap();

        assert_probability_distribution(&forward.probabilities);
        assert_probability_distribution(&reverse.probabilities);
        assert!((forward.probabilities[0] - reverse.probabilities[1]).abs() < 1e-12);
        assert!((forward.probabilities[1] - reverse.probabilities[0]).abs() < 1e-12);
        for index in 2..5 {
            assert!((forward.probabilities[index] - reverse.probabilities[index]).abs() < 1e-12);
        }
    }

    #[test]
    fn multiway_model_learns_preference_tie_neither_and_missing_context() {
        let model = trained_multiway_model();
        let high = AestheticScore::uniform(0.9);
        let low = AestheticScore::uniform(0.1);
        let balanced = AestheticScore::uniform(0.8);
        let sparse = AestheticScore::uniform(0.1);

        let cases = [
            (&high, &low, 1.0, MultiwayPairwiseResponse::PreferA),
            (&low, &high, 1.0, MultiwayPairwiseResponse::PreferB),
            (&balanced, &balanced, 1.0, MultiwayPairwiseResponse::Tie),
            (&sparse, &sparse, 1.0, MultiwayPairwiseResponse::Neither),
            (
                &high,
                &low,
                0.0,
                MultiwayPairwiseResponse::InsufficientContext,
            ),
        ];

        for (index, (item_a, item_b, context, expected)) in cases.iter().enumerate() {
            let prediction = model
                .predict(&format!("class-{index}"), item_a, item_b, *context)
                .unwrap();
            assert_probability_distribution(&prediction.probabilities);
            let predicted_class = prediction
                .probabilities
                .iter()
                .enumerate()
                .max_by(|left, right| left.1.total_cmp(right.1))
                .map(|(class, _)| class)
                .unwrap();
            assert_eq!(predicted_class, expected.index());
            assert!(prediction.probabilities[predicted_class] > 0.8);
        }
    }

    #[test]
    fn multiway_model_preserves_provenance_and_exact_rater_identity() {
        let mut model = MultiwayPreferenceModel::new(MultiwayPreferenceConfig::default()).unwrap();
        let high = AestheticScore::uniform(0.9);
        let low = AestheticScore::uniform(0.1);
        model
            .train_pairwise(
                &high,
                &low,
                MultiwayPairwiseResponse::PreferA,
                1.0,
                1.0,
                PreferenceSource::Human,
            )
            .unwrap();
        model
            .train_pairwise(
                &low,
                &high,
                MultiwayPairwiseResponse::PreferB,
                1.0,
                0.5,
                PreferenceSource::Analyst,
            )
            .unwrap();

        assert_eq!(model.examples_seen(), 2);
        assert_eq!(model.source_count(PreferenceSource::Human), 1);
        assert_eq!(model.source_count(PreferenceSource::Analyst), 1);
        assert_eq!(model.source_count(PreferenceSource::SelfCritic), 0);

        let personalized = model
            .predict_for_rater("query-1", "listener-42", &high, &low, 1.0)
            .unwrap();
        assert_eq!(personalized.rater_id, "listener-42");
        let population = model.predict("query-1", &high, &low, 1.0).unwrap();
        assert_eq!(personalized.probabilities, population.probabilities);
    }

    #[test]
    fn multiway_model_rejects_invalid_training_and_prediction_inputs() {
        assert!(matches!(
            MultiwayPreferenceModel::new(MultiwayPreferenceConfig {
                learning_rate: f64::NAN,
                l2: 0.0,
            }),
            Err(MultiwayModelError::InvalidLearningRate(_))
        ));
        assert!(matches!(
            MultiwayPreferenceModel::new(MultiwayPreferenceConfig {
                learning_rate: 0.05,
                l2: -1.0,
            }),
            Err(MultiwayModelError::InvalidL2(_))
        ));

        let mut model = MultiwayPreferenceModel::new(MultiwayPreferenceConfig::default()).unwrap();
        let valid = AestheticScore::uniform(0.5);
        let mut invalid = AestheticScore::uniform(0.5);
        invalid.harmony = f32::NAN;
        assert!(matches!(
            model.train_pairwise(
                &invalid,
                &valid,
                MultiwayPairwiseResponse::PreferA,
                1.0,
                1.0,
                PreferenceSource::Human
            ),
            Err(MultiwayModelError::InvalidAestheticScore(_))
        ));
        assert!(matches!(
            model.train_pairwise(
                &valid,
                &valid,
                MultiwayPairwiseResponse::PreferA,
                1.0,
                1.1,
                PreferenceSource::Human
            ),
            Err(MultiwayModelError::InvalidConfidence(_))
        ));
        assert!(matches!(
            model.predict("q", &valid, &valid, f64::NAN),
            Err(MultiwayModelError::InvalidContextCompleteness(_))
        ));
        assert!(matches!(
            model.predict_for_rater("", "r1", &valid, &valid, 1.0),
            Err(MultiwayModelError::EmptyQueryId)
        ));
        assert!(matches!(
            model.predict_for_rater("q", " ", &valid, &valid, 1.0),
            Err(MultiwayModelError::EmptyRaterId)
        ));
        assert_eq!(model.examples_seen(), 0);
    }

    #[test]
    fn native_taste_model_adapter_learns_pairwise_human_preference() {
        let mut adapter = TasteModelPairwiseAdapter::new();
        let preferred = AestheticScore::uniform(0.9);
        let rejected = AestheticScore::uniform(0.1);
        for _ in 0..100 {
            adapter
                .train_pairwise(
                    &preferred,
                    &rejected,
                    PairwiseChoice::A,
                    1.0,
                    PreferenceSource::Human,
                )
                .unwrap();
        }
        let prediction = adapter
            .predict("human-pair", &preferred, &rejected)
            .unwrap();
        assert!(prediction.probability_a > 0.9);
        assert_eq!(adapter.source_count(PreferenceSource::Human), 100);
        assert_eq!(adapter.source_count(PreferenceSource::SelfCritic), 0);
    }

    #[test]
    fn taste_model_adapter_estimates_covariance_from_its_training_history() {
        let mut adapter = TasteModelPairwiseAdapter::new();
        let preferred = AestheticScore::uniform(0.9);
        let rejected = AestheticScore::uniform(0.1);
        for _ in 0..10 {
            adapter
                .train_pairwise(
                    &preferred,
                    &rejected,
                    PairwiseChoice::A,
                    1.0,
                    PreferenceSource::Human,
                )
                .unwrap();
        }
        assert_eq!(adapter.covariance_observations(), 10);
        let covariance = adapter.estimate_covariance(1.0).unwrap();
        assert!(covariance[0][0] < 1.0);
        assert!(covariance[1][1] < 1.0);
    }

    #[test]
    fn native_taste_model_adapter_preserves_evidence_provenance() {
        let mut adapter = TasteModelPairwiseAdapter::new();
        let a = AestheticScore::uniform(0.8);
        let b = AestheticScore::uniform(0.2);
        adapter
            .train_pairwise(&a, &b, PairwiseChoice::A, 1.0, PreferenceSource::SelfCritic)
            .unwrap();
        assert_eq!(adapter.source_count(PreferenceSource::Human), 0);
        assert_eq!(adapter.source_count(PreferenceSource::SelfCritic), 1);
    }

    #[test]
    fn native_taste_model_adapter_rejects_invalid_inputs() {
        let mut adapter = TasteModelPairwiseAdapter::new();
        let valid = AestheticScore::uniform(0.5);
        let mut invalid = AestheticScore::uniform(0.5);
        invalid.order = f32::NAN;
        assert!(matches!(
            adapter.train_pairwise(
                &invalid,
                &valid,
                PairwiseChoice::A,
                1.0,
                PreferenceSource::Human
            ),
            Err(TasteModelAdapterError::InvalidScoreFeature { .. })
        ));
        assert!(matches!(
            adapter.train_pairwise(
                &valid,
                &valid,
                PairwiseChoice::A,
                f32::NAN,
                PreferenceSource::Human
            ),
            Err(TasteModelAdapterError::InvalidConfidence(_))
        ));
    }

    fn multiway_rating(
        query_id: &str,
        rater_id: &str,
        response: MultiwayPairwiseResponse,
    ) -> MultiwayPairwiseRating {
        MultiwayPairwiseRating {
            query_id: query_id.to_owned(),
            rater_id: rater_id.to_owned(),
            response,
        }
    }

    #[test]
    fn multiway_human_reliability_is_one_for_consensus_and_zero_for_pooled_chance() {
        let consensus = vec![
            multiway_rating("q1", "r1", MultiwayPairwiseResponse::Tie),
            multiway_rating("q1", "r2", MultiwayPairwiseResponse::Tie),
            multiway_rating("q2", "r1", MultiwayPairwiseResponse::PreferA),
            multiway_rating("q2", "r2", MultiwayPairwiseResponse::PreferA),
        ];
        let consensus_report = score_multiway_human_reliability(&consensus).unwrap();
        assert_eq!(consensus_report.krippendorff_alpha_nominal, Some(1.0));
        assert_eq!(consensus_report.queries, 2);
        assert_eq!(consensus_report.raters, 2);

        let chance_level = vec![
            multiway_rating("q1", "r1", MultiwayPairwiseResponse::PreferA),
            multiway_rating("q1", "r2", MultiwayPairwiseResponse::PreferB),
            multiway_rating("q2", "r1", MultiwayPairwiseResponse::PreferA),
            multiway_rating("q2", "r2", MultiwayPairwiseResponse::PreferA),
        ];
        let chance_report = score_multiway_human_reliability(&chance_level).unwrap();
        assert!(chance_report.krippendorff_alpha_nominal.unwrap().abs() < 1e-12);
    }

    #[test]
    fn multiway_human_reliability_is_undefined_without_class_variation() {
        let ratings = vec![
            multiway_rating("q1", "r1", MultiwayPairwiseResponse::PreferA),
            multiway_rating("q1", "r2", MultiwayPairwiseResponse::PreferA),
            multiway_rating("q2", "r1", MultiwayPairwiseResponse::PreferA),
        ];
        let report = score_multiway_human_reliability(&ratings).unwrap();
        assert_eq!(report.krippendorff_alpha_nominal, None);
        assert_eq!(report.expected_disagreement, 0.0);
    }

    #[test]
    fn multiway_human_reliability_rejects_duplicate_rater_query_rows() {
        let ratings = vec![
            multiway_rating("q1", "r1", MultiwayPairwiseResponse::Tie),
            multiway_rating("q1", "r1", MultiwayPairwiseResponse::PreferA),
        ];
        assert!(matches!(
            score_multiway_human_reliability(&ratings),
            Err(MultiwayReliabilityError::DuplicateRating { .. })
        ));
    }

    #[test]
    fn empirical_multiway_prior_matches_smoothed_training_prevalence() {
        let ratings = vec![
            multiway_rating("q1", "r1", MultiwayPairwiseResponse::PreferA),
            multiway_rating("q2", "r2", MultiwayPairwiseResponse::PreferA),
            multiway_rating("q3", "r3", MultiwayPairwiseResponse::PreferA),
            multiway_rating("q4", "r4", MultiwayPairwiseResponse::Tie),
        ];
        let prior = fit_multiway_class_prior(&ratings, 1.0).unwrap();
        assert_eq!(prior.counts, [3, 0, 1, 0, 0]);
        assert!((prior.probabilities[0] - 4.0 / 9.0).abs() < 1e-12);
        assert!((prior.probabilities[2] - 2.0 / 9.0).abs() < 1e-12);
        assert!((prior.probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let predictions = prior.predict_for_queries(["test-1", "test-2"]).unwrap();
        assert_eq!(predictions.len(), 2);
        assert_eq!(predictions[0].probabilities, predictions[1].probabilities);
    }

    #[test]
    fn empirical_multiway_prior_rejects_empty_or_invalid_fit_contracts() {
        assert!(matches!(
            fit_multiway_class_prior(&[], 1.0),
            Err(MultiwayPriorError::EmptyTrainingRatings)
        ));
        let ratings = vec![multiway_rating("q1", "r1", MultiwayPairwiseResponse::Tie)];
        assert!(matches!(
            fit_multiway_class_prior(&ratings, 0.0),
            Err(MultiwayPriorError::InvalidSmoothing(_))
        ));
        let prior = fit_multiway_class_prior(&ratings, 1.0).unwrap();
        assert!(matches!(
            prior.predict(" "),
            Err(MultiwayPriorError::EmptyQueryId)
        ));
    }

    #[test]
    fn empirical_multiway_prior_rejects_duplicate_and_empty_training_keys() {
        let duplicate = vec![
            multiway_rating("q1", "r1", MultiwayPairwiseResponse::PreferA),
            multiway_rating("q1", "r1", MultiwayPairwiseResponse::Tie),
        ];
        assert!(matches!(
            fit_multiway_class_prior(&duplicate, 1.0),
            Err(MultiwayPriorError::DuplicateTrainingRating { .. })
        ));
        let empty = vec![multiway_rating(
            " ",
            "r1",
            MultiwayPairwiseResponse::PreferA,
        )];
        assert!(matches!(
            fit_multiway_class_prior(&empty, 1.0),
            Err(MultiwayPriorError::EmptyRatingIdentifier { .. })
        ));
    }

    #[test]
    fn multiway_population_scorer_preserves_ties_neither_and_context_requests() {
        let ratings = vec![
            multiway_rating("q1", "r1", MultiwayPairwiseResponse::Tie),
            multiway_rating("q2", "r2", MultiwayPairwiseResponse::Neither),
            multiway_rating("q3", "r3", MultiwayPairwiseResponse::InsufficientContext),
        ];
        let predictions = vec![
            PopulationMultiwayPrediction {
                query_id: "q1".to_owned(),
                probabilities: [0.02, 0.02, 0.92, 0.02, 0.02],
            },
            PopulationMultiwayPrediction {
                query_id: "q2".to_owned(),
                probabilities: [0.02, 0.02, 0.02, 0.92, 0.02],
            },
            PopulationMultiwayPrediction {
                query_id: "q3".to_owned(),
                probabilities: [0.02, 0.02, 0.02, 0.02, 0.92],
            },
        ];
        let metrics = score_multiway_population(&ratings, &predictions).unwrap();
        assert_eq!(metrics.response_counts, [0, 0, 1, 1, 1]);
        assert_eq!(metrics.accuracy, 1.0);
        assert_eq!(metrics.raters, 3);
    }

    #[test]
    fn multiway_personalized_scorer_uses_exact_rater_query_keys() {
        let ratings = vec![
            multiway_rating("q1", "r1", MultiwayPairwiseResponse::PreferA),
            multiway_rating("q1", "r2", MultiwayPairwiseResponse::Tie),
        ];
        let predictions = vec![
            PersonalizedMultiwayPrediction {
                query_id: "q1".to_owned(),
                rater_id: "r1".to_owned(),
                probabilities: [0.9, 0.025, 0.025, 0.025, 0.025],
            },
            PersonalizedMultiwayPrediction {
                query_id: "q1".to_owned(),
                rater_id: "r2".to_owned(),
                probabilities: [0.025, 0.025, 0.9, 0.025, 0.025],
            },
        ];
        let metrics = score_multiway_personalized(&ratings, &predictions).unwrap();
        assert_eq!(metrics.accuracy, 1.0);
        assert_eq!(metrics.response_counts, [1, 0, 1, 0, 0]);
    }

    #[test]
    fn multiway_classwise_calibration_error_is_zero_for_correct_one_hot_predictions() {
        let responses = [
            MultiwayPairwiseResponse::PreferA,
            MultiwayPairwiseResponse::PreferB,
            MultiwayPairwiseResponse::Tie,
            MultiwayPairwiseResponse::Neither,
            MultiwayPairwiseResponse::InsufficientContext,
        ];
        let predictions = [
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0],
        ];
        let ratings = responses
            .iter()
            .enumerate()
            .map(|(index, response)| {
                multiway_rating(&format!("q-{index}"), &format!("r-{index}"), *response)
            })
            .collect::<Vec<_>>();
        let predictions = predictions
            .iter()
            .enumerate()
            .map(|(index, probabilities)| PopulationMultiwayPrediction {
                query_id: format!("q-{index}"),
                probabilities: *probabilities,
            })
            .collect::<Vec<_>>();
        let metrics = score_multiway_population(&ratings, &predictions).unwrap();
        assert!(
            metrics
                .classwise_ece_10_bin
                .iter()
                .all(|value| value.abs() < 1e-12)
        );
        assert!(metrics.mean_classwise_ece_10_bin.abs() < 1e-12);
    }

    #[test]
    fn multiway_classwise_calibration_error_detects_overconfidence() {
        let ratings = vec![
            multiway_rating("q1", "r1", MultiwayPairwiseResponse::PreferB),
            multiway_rating("q2", "r2", MultiwayPairwiseResponse::PreferB),
            multiway_rating("q3", "r3", MultiwayPairwiseResponse::Tie),
        ];
        let predictions = vec![
            PopulationMultiwayPrediction {
                query_id: "q1".to_owned(),
                probabilities: [0.95, 0.02, 0.01, 0.01, 0.01],
            },
            PopulationMultiwayPrediction {
                query_id: "q2".to_owned(),
                probabilities: [0.95, 0.02, 0.01, 0.01, 0.01],
            },
            PopulationMultiwayPrediction {
                query_id: "q3".to_owned(),
                probabilities: [0.95, 0.02, 0.01, 0.01, 0.01],
            },
        ];
        let metrics = score_multiway_population(&ratings, &predictions).unwrap();
        assert!(metrics.mean_classwise_ece_10_bin > 0.05);
        assert!(metrics.classwise_ece_10_bin[0] > 0.5);
    }

    #[test]
    fn multiway_class_balanced_accuracy_exposes_minority_response_collapse() {
        let mut ratings = Vec::new();
        let mut predictions = Vec::new();
        for index in 0..9 {
            let query_id = format!("common-{index}");
            ratings.push(multiway_rating(
                &query_id,
                &format!("listener-{index}"),
                MultiwayPairwiseResponse::PreferA,
            ));
            predictions.push(PopulationMultiwayPrediction {
                query_id,
                probabilities: [0.9, 0.025, 0.025, 0.025, 0.025],
            });
        }
        ratings.push(multiway_rating(
            "minority-tie",
            "listener-minority",
            MultiwayPairwiseResponse::Tie,
        ));
        predictions.push(PopulationMultiwayPrediction {
            query_id: "minority-tie".to_owned(),
            probabilities: [0.9, 0.025, 0.025, 0.025, 0.025],
        });

        let metrics = score_multiway_population(&ratings, &predictions).unwrap();
        assert!((metrics.accuracy - 0.9).abs() < 1e-12);
        assert_eq!(metrics.class_balanced_accuracy, Some(0.5));
        assert_eq!(metrics.confusion_matrix[0][0], 9);
        assert_eq!(metrics.confusion_matrix[2][0], 1);
    }

    #[test]
    fn multiway_scorer_rejects_malformed_mass_and_duplicate_ratings() {
        let ratings = vec![multiway_rating("q1", "r1", MultiwayPairwiseResponse::Tie)];
        let malformed = vec![PopulationMultiwayPrediction {
            query_id: "q1".to_owned(),
            probabilities: [0.2, 0.2, 0.2, 0.2, 0.1],
        }];
        assert!(matches!(
            score_multiway_population(&ratings, &malformed),
            Err(MultiwayScoringError::ProbabilityMassMismatch { .. })
        ));

        let duplicates = vec![
            multiway_rating("q1", "r1", MultiwayPairwiseResponse::Tie),
            multiway_rating("q1", "r1", MultiwayPairwiseResponse::PreferA),
        ];
        let valid = vec![PopulationMultiwayPrediction {
            query_id: "q1".to_owned(),
            probabilities: [0.2; 5],
        }];
        assert!(matches!(
            score_multiway_population(&duplicates, &valid),
            Err(MultiwayScoringError::DuplicateRating { .. })
        ));
    }

    #[test]
    fn multiway_query_macro_scores_prevent_dense_queries_from_dominating() {
        let ratings = vec![
            multiway_rating("q1", "r1", MultiwayPairwiseResponse::PreferA),
            multiway_rating("q2", "r1", MultiwayPairwiseResponse::PreferB),
            multiway_rating("q2", "r2", MultiwayPairwiseResponse::PreferB),
            multiway_rating("q2", "r3", MultiwayPairwiseResponse::PreferB),
        ];
        let predictions = vec![
            PopulationMultiwayPrediction {
                query_id: "q1".to_owned(),
                probabilities: [0.6, 0.1, 0.1, 0.1, 0.1],
            },
            PopulationMultiwayPrediction {
                query_id: "q2".to_owned(),
                probabilities: [0.6, 0.1, 0.1, 0.1, 0.1],
            },
        ];
        let metrics = score_multiway_population(&ratings, &predictions).unwrap();
        assert!((metrics.brier_score - 0.95).abs() < 1e-12);
        assert!((metrics.query_macro_brier_score - 0.70).abs() < 1e-12);
        assert!((metrics.accuracy - 0.25).abs() < 1e-12);
        assert!((metrics.query_macro_accuracy - 0.5).abs() < 1e-12);
    }

    #[test]
    fn multiway_scoring_is_invariant_to_rating_and_prediction_row_order() {
        let ratings = vec![
            multiway_rating("q1", "r1", MultiwayPairwiseResponse::PreferA),
            multiway_rating("q1", "r2", MultiwayPairwiseResponse::Tie),
            multiway_rating("q2", "r1", MultiwayPairwiseResponse::Neither),
        ];
        let predictions = vec![
            PopulationMultiwayPrediction {
                query_id: "q1".to_owned(),
                probabilities: [0.4, 0.1, 0.4, 0.05, 0.05],
            },
            PopulationMultiwayPrediction {
                query_id: "q2".to_owned(),
                probabilities: [0.05, 0.05, 0.05, 0.8, 0.05],
            },
        ];
        let first = score_multiway_population(&ratings, &predictions).unwrap();
        let mut reordered_ratings = ratings.clone();
        reordered_ratings.reverse();
        let mut reordered_predictions = predictions.clone();
        reordered_predictions.reverse();
        let second = score_multiway_population(&reordered_ratings, &reordered_predictions).unwrap();
        assert!((first.brier_score - second.brier_score).abs() < 1e-12);
        let mut second_with_canonical_brier = second;
        second_with_canonical_brier.brier_score = first.brier_score;
        assert_eq!(first, second_with_canonical_brier);
    }

    #[test]
    fn multiway_scorer_rejects_missing_and_extra_personalized_predictions() {
        let ratings = vec![multiway_rating(
            "q1",
            "r1",
            MultiwayPairwiseResponse::PreferB,
        )];
        let missing = vec![PersonalizedMultiwayPrediction {
            query_id: "q2".to_owned(),
            rater_id: "r1".to_owned(),
            probabilities: [0.2; 5],
        }];
        assert!(matches!(
            score_multiway_personalized(&ratings, &missing),
            Err(MultiwayScoringError::MissingPersonalizedPrediction { .. })
        ));

        let extra = vec![
            PersonalizedMultiwayPrediction {
                query_id: "q1".to_owned(),
                rater_id: "r1".to_owned(),
                probabilities: [0.1, 0.6, 0.1, 0.1, 0.1],
            },
            PersonalizedMultiwayPrediction {
                query_id: "q-extra".to_owned(),
                rater_id: "r1".to_owned(),
                probabilities: [0.1, 0.6, 0.1, 0.1, 0.1],
            },
        ];
        assert!(matches!(
            score_multiway_personalized(&ratings, &extra),
            Err(MultiwayScoringError::UnexpectedPersonalizedPrediction { .. })
        ));
    }

    #[test]
    fn population_scorer_preserves_disagreement() {
        let ratings = vec![
            rating("pair-1", "r1", PairwiseChoice::A),
            rating("pair-1", "r2", PairwiseChoice::A),
            rating("pair-1", "r3", PairwiseChoice::B),
            rating("pair-1", "r4", PairwiseChoice::B),
        ];
        let predictions = vec![PopulationPairwisePrediction {
            query_id: "pair-1".to_owned(),
            probability_a: 0.5,
        }];
        let metrics = score_pairwise_population(&ratings, &predictions).unwrap();
        assert_eq!(metrics.queries, 1);
        assert_eq!(metrics.raters, 4);
        assert_eq!(metrics.ratings, 4);
        assert!((metrics.brier_score - 0.25).abs() < 1e-12);
        assert!((metrics.accuracy - 0.5).abs() < 1e-12);
    }

    #[test]
    fn pairwise_balanced_accuracy_exposes_choice_prevalence_baseline() {
        let mut ratings = Vec::new();
        for index in 0..60 {
            ratings.push(rating(
                "imbalanced",
                &format!("rater-a-{index}"),
                PairwiseChoice::A,
            ));
        }
        for index in 0..40 {
            ratings.push(rating(
                "imbalanced",
                &format!("rater-b-{index}"),
                PairwiseChoice::B,
            ));
        }
        let predictions = vec![PopulationPairwisePrediction {
            query_id: "imbalanced".to_owned(),
            probability_a: 0.9,
        }];
        let metrics = score_pairwise_population(&ratings, &predictions).unwrap();
        assert_eq!(metrics.accuracy, 0.6);
        assert_eq!(metrics.class_balanced_accuracy, Some(0.5));
        assert_eq!(metrics.choice_counts, [60, 40]);
        assert_eq!(metrics.confusion_matrix, [[60, 0], [40, 0]]);
    }

    #[test]
    fn personalized_scorer_uses_exact_rater_query_pairs() {
        let ratings = vec![
            rating("pair-1", "r1", PairwiseChoice::A),
            rating("pair-1", "r2", PairwiseChoice::B),
        ];
        let predictions = vec![
            PersonalizedPairwisePrediction {
                query_id: "pair-1".to_owned(),
                rater_id: "r1".to_owned(),
                probability_a: 0.95,
            },
            PersonalizedPairwisePrediction {
                query_id: "pair-1".to_owned(),
                rater_id: "r2".to_owned(),
                probability_a: 0.05,
            },
        ];
        let metrics = score_pairwise_personalized(&ratings, &predictions).unwrap();
        assert_eq!(metrics.accuracy, 1.0);
        assert!(metrics.log_loss < 0.06);
    }

    #[test]
    fn query_macro_metrics_do_not_let_heavily_rated_pairs_dominate() {
        let ratings = vec![
            rating("q1", "r1", PairwiseChoice::A),
            rating("q2", "r1", PairwiseChoice::B),
            rating("q2", "r2", PairwiseChoice::B),
            rating("q2", "r3", PairwiseChoice::B),
        ];
        let predictions = vec![
            PopulationPairwisePrediction {
                query_id: "q1".to_owned(),
                probability_a: 0.9,
            },
            PopulationPairwisePrediction {
                query_id: "q2".to_owned(),
                probability_a: 0.9,
            },
        ];
        let metrics = score_pairwise_population(&ratings, &predictions).unwrap();
        assert!((metrics.brier_score - 0.61).abs() < 1e-12);
        assert!((metrics.query_macro_brier_score - 0.41).abs() < 1e-12);
        assert!((metrics.accuracy - 0.25).abs() < 1e-12);
        assert!((metrics.query_macro_accuracy - 0.5).abs() < 1e-12);
    }

    #[test]
    fn covariance_estimator_starts_at_prior_and_updates_in_observed_direction() {
        let prior = estimate_preference_covariance(&[0.0; 4], &[], 2.0).unwrap();
        assert!((prior[0][0] - 0.5).abs() < 1e-12);
        assert!((prior[1][1] - 0.5).abs() < 1e-12);

        let observations = [PreferenceCovarianceObservation {
            feature_difference: [1.0, 0.0, 0.0, 0.0],
            confidence_weight: 1.0,
        }];
        let updated = estimate_preference_covariance(&[0.0; 4], &observations, 1.0).unwrap();
        assert!((updated[0][0] - 0.8).abs() < 1e-12);
        assert!((updated[1][1] - 1.0).abs() < 1e-12);
        assert!(updated[0][1].abs() < 1e-12);
    }

    #[test]
    fn non_positive_semidefinite_covariance_is_rejected() {
        let covariance = [
            [1.0, 2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        assert!(matches!(
            select_preference_queries(
                &[candidate("q1", 0.5, [1.0, 0.0, 0.0, 0.0], 1.0)],
                AcquisitionBudget {
                    max_queries: 1,
                    max_cost_units: 1.0,
                },
                AcquisitionStrategy::FisherDOptimal,
                Some(&covariance),
            ),
            Err(AcquisitionError::NonPositiveSemidefiniteCovariance { .. })
        ));
    }

    #[test]
    fn duplicate_rater_query_rows_are_rejected() {
        let ratings = vec![
            rating("pair-1", "r1", PairwiseChoice::A),
            rating("pair-1", "r1", PairwiseChoice::B),
        ];
        let predictions = vec![PopulationPairwisePrediction {
            query_id: "pair-1".to_owned(),
            probability_a: 0.7,
        }];
        assert!(matches!(
            score_pairwise_population(&ratings, &predictions),
            Err(PairwiseScoringError::DuplicateRating { .. })
        ));
    }

    #[test]
    fn personalized_prediction_must_match_rater_and_query() {
        let ratings = vec![rating("pair-1", "r1", PairwiseChoice::A)];
        let predictions = vec![PersonalizedPairwisePrediction {
            query_id: "pair-2".to_owned(),
            rater_id: "r1".to_owned(),
            probability_a: 0.7,
        }];
        assert!(matches!(
            score_pairwise_personalized(&ratings, &predictions),
            Err(PairwiseScoringError::MissingPersonalizedPrediction { .. })
        ));
    }

    #[test]
    fn fisher_d_optimal_prefers_informative_feature_directions() {
        let covariance = identity_covariance();
        let candidates = vec![
            candidate("weak", 0.5, [0.1, 0.0, 0.0, 0.0], 1.0),
            candidate("strong", 0.5, [1.0, 0.0, 0.0, 0.0], 1.0),
        ];
        let result = select_preference_queries(
            &candidates,
            AcquisitionBudget {
                max_queries: 1,
                max_cost_units: 2.0,
            },
            AcquisitionStrategy::FisherDOptimal,
            Some(&covariance),
        )
        .unwrap();
        assert_eq!(result.selected[0].query_id, "strong");
        assert!(result.selected[0].fisher_gain_nats.unwrap() > 0.0);
    }

    #[test]
    fn fisher_batch_selector_avoids_redundant_feature_directions() {
        let covariance = identity_covariance();
        let candidates = vec![
            candidate("a-first", 0.5, [1.0, 0.0, 0.0, 0.0], 1.0),
            candidate("b-redundant", 0.5, [0.9, 0.0, 0.0, 0.0], 1.0),
            candidate("z-orthogonal", 0.5, [0.0, 1.0, 0.0, 0.0], 1.0),
        ];
        let result = select_preference_queries(
            &candidates,
            AcquisitionBudget {
                max_queries: 2,
                max_cost_units: 2.0,
            },
            AcquisitionStrategy::FisherDOptimal,
            Some(&covariance),
        )
        .unwrap();
        assert_eq!(result.selected[0].query_id, "a-first");
        assert_eq!(result.selected[1].query_id, "z-orthogonal");
    }

    #[test]
    fn fisher_selector_accounts_for_cost_and_predictive_uncertainty() {
        let covariance = identity_covariance();
        let candidates = vec![
            candidate("expensive", 0.5, [1.0, 0.0, 0.0, 0.0], 2.0),
            candidate("cheap", 0.5, [0.7, 0.0, 0.0, 0.0], 0.5),
            candidate("certain", 0.99, [1.0, 0.0, 0.0, 0.0], 0.5),
        ];
        let result = select_preference_queries(
            &candidates,
            AcquisitionBudget {
                max_queries: 1,
                max_cost_units: 1.0,
            },
            AcquisitionStrategy::FisherDOptimal,
            Some(&covariance),
        )
        .unwrap();
        assert_eq!(result.selected[0].query_id, "cheap");
    }

    #[test]
    fn entropy_policy_selects_close_comparison() {
        let candidates = vec![
            candidate("close", 0.5, [0.0; 4], 1.0),
            candidate("obvious", 0.95, [0.0; 4], 1.0),
        ];
        let result = select_preference_queries(
            &candidates,
            AcquisitionBudget {
                max_queries: 1,
                max_cost_units: 1.0,
            },
            AcquisitionStrategy::PredictiveEntropy,
            None,
        )
        .unwrap();
        assert_eq!(result.selected[0].query_id, "close");
    }

    #[test]
    fn random_policy_is_reproducible_and_content_independent() {
        let candidates = vec![
            candidate("q1", 0.99, [0.0; 4], 1.0),
            candidate("q2", 0.01, [1.0; 4], 1.0),
            candidate("q3", 0.50, [0.1; 4], 1.0),
        ];
        let budget = AcquisitionBudget {
            max_queries: 3,
            max_cost_units: 3.0,
        };
        let first = select_preference_queries(
            &candidates,
            budget,
            AcquisitionStrategy::Random { seed: 42 },
            None,
        )
        .unwrap();
        let second = select_preference_queries(
            &candidates,
            budget,
            AcquisitionStrategy::Random { seed: 42 },
            None,
        )
        .unwrap();
        assert_eq!(
            first
                .selected
                .iter()
                .map(|q| &q.query_id)
                .collect::<Vec<_>>(),
            second
                .selected
                .iter()
                .map(|q| &q.query_id)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn selection_never_exceeds_query_or_cost_budget() {
        let candidates = vec![
            candidate("q1", 0.5, [1.0, 0.0, 0.0, 0.0], 0.8),
            candidate("q2", 0.5, [0.8, 0.0, 0.0, 0.0], 0.8),
            candidate("q3", 0.5, [0.6, 0.0, 0.0, 0.0], 0.8),
        ];
        let result = select_preference_queries(
            &candidates,
            AcquisitionBudget {
                max_queries: 3,
                max_cost_units: 1.6,
            },
            AcquisitionStrategy::FisherDOptimal,
            Some(&identity_covariance()),
        )
        .unwrap();
        assert_eq!(result.selected.len(), 2);
        assert!(result.total_cost_units <= 1.6 + 1e-12);
        assert!(result.remaining_cost_units >= 0.0);
    }

    #[test]
    fn asymmetric_covariance_is_rejected() {
        let mut covariance = identity_covariance();
        covariance[0][1] = 0.2;
        assert!(matches!(
            select_preference_queries(
                &[candidate("q1", 0.5, [1.0, 0.0, 0.0, 0.0], 1.0)],
                AcquisitionBudget {
                    max_queries: 1,
                    max_cost_units: 1.0,
                },
                AcquisitionStrategy::FisherDOptimal,
                Some(&covariance),
            ),
            Err(AcquisitionError::AsymmetricCovariance { .. })
        ));
    }

    #[test]
    fn duplicate_queries_are_rejected() {
        let candidates = vec![
            candidate("same", 0.5, [1.0, 0.0, 0.0, 0.0], 1.0),
            candidate("same", 0.4, [0.5, 0.0, 0.0, 0.0], 1.0),
        ];
        assert!(matches!(
            select_preference_queries(
                &candidates,
                AcquisitionBudget {
                    max_queries: 1,
                    max_cost_units: 1.0,
                },
                AcquisitionStrategy::PredictiveEntropy,
                None,
            ),
            Err(AcquisitionError::DuplicateQueryId { .. })
        ));
    }

    fn active_candidate(
        query_id: &str,
        item_a_id: &str,
        item_b_id: &str,
        item_a: f32,
        item_b: f32,
        observed_choice: PairwiseChoice,
    ) -> ActivePreferenceCandidate {
        ActivePreferenceCandidate {
            query_id: query_id.to_owned(),
            item_a_id: item_a_id.to_owned(),
            item_b_id: item_b_id.to_owned(),
            item_a: AestheticScore::uniform(item_a),
            item_b: AestheticScore::uniform(item_b),
            observed_choice,
            confidence: 1.0,
            cost_units: 1.0,
        }
    }

    fn active_held_out(
        query_id: &str,
        item_a_id: &str,
        item_b_id: &str,
        item_a: f32,
        item_b: f32,
        observed_choice: PairwiseChoice,
    ) -> ActivePreferenceHeldOutPair {
        ActivePreferenceHeldOutPair {
            query_id: query_id.to_owned(),
            item_a_id: item_a_id.to_owned(),
            item_b_id: item_b_id.to_owned(),
            item_a: AestheticScore::uniform(item_a),
            item_b: AestheticScore::uniform(item_b),
            observed_choice,
        }
    }

    #[test]
    fn sequential_active_session_records_zero_to_n_query_checkpoints() {
        let initial = TasteModelPairwiseAdapter::new();
        let candidates = vec![
            active_candidate("q1", "q1-a", "q1-b", 0.9, 0.1, PairwiseChoice::A),
            active_candidate("q2", "q2-a", "q2-b", 0.2, 0.8, PairwiseChoice::B),
            active_candidate("q3", "q3-a", "q3-b", 0.8, 0.2, PairwiseChoice::A),
        ];
        let held_out = vec![
            active_held_out("h1", "h1-a", "h1-b", 0.9, 0.1, PairwiseChoice::A),
            active_held_out("h2", "h2-a", "h2-b", 0.1, 0.9, PairwiseChoice::B),
        ];
        let result = run_active_preference_session(
            &initial,
            "target-rater",
            &candidates,
            &held_out,
            ActivePreferenceSessionConfig {
                max_queries: 2,
                max_cost_units: 2.0,
                prior_precision: 1.0,
            },
            AcquisitionStrategy::FisherDOptimal,
        )
        .unwrap();

        assert_eq!(result.selected_queries.len(), 2);
        assert_eq!(
            result
                .checkpoints
                .iter()
                .map(|point| point.queries_asked)
                .collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert_eq!(result.total_cost_units, 2.0);
        assert_eq!(
            initial.examples_seen(),
            0,
            "the caller's population prior must not be mutated"
        );
        assert!(
            result
                .final_weights
                .iter()
                .any(|weight| weight.abs() > 1e-6)
        );
        assert!(
            result
                .checkpoints
                .iter()
                .all(|point| point.held_out_metrics.ratings == 2)
        );
    }

    #[test]
    fn active_session_stops_at_the_cost_budget() {
        let initial = TasteModelPairwiseAdapter::new();
        let candidates = vec![
            active_candidate("q1", "q1-a", "q1-b", 0.9, 0.1, PairwiseChoice::A),
            active_candidate("q2", "q2-a", "q2-b", 0.8, 0.2, PairwiseChoice::A),
            active_candidate("q3", "q3-a", "q3-b", 0.7, 0.3, PairwiseChoice::A),
        ];
        let held_out = vec![active_held_out(
            "h1",
            "h1-a",
            "h1-b",
            0.9,
            0.1,
            PairwiseChoice::A,
        )];
        let result = run_active_preference_session(
            &initial,
            "target-rater",
            &candidates,
            &held_out,
            ActivePreferenceSessionConfig {
                max_queries: 3,
                max_cost_units: 1.5,
                prior_precision: 1.0,
            },
            AcquisitionStrategy::PredictiveEntropy,
        )
        .unwrap();

        assert_eq!(result.selected_queries.len(), 1);
        assert_eq!(result.total_cost_units, 1.0);
        assert_eq!(result.remaining_cost_units, 0.5);
        assert_eq!(result.checkpoints.len(), 2);
    }

    #[test]
    fn held_out_labels_cannot_change_acquisition_order() {
        let initial = TasteModelPairwiseAdapter::new();
        let candidates = vec![
            active_candidate("q1", "q1-a", "q1-b", 0.9, 0.1, PairwiseChoice::A),
            active_candidate("q2", "q2-a", "q2-b", 0.1, 0.9, PairwiseChoice::B),
            active_candidate("q3", "q3-a", "q3-b", 0.8, 0.2, PairwiseChoice::A),
        ];
        let held_out_a = vec![active_held_out(
            "holdout",
            "holdout-a",
            "holdout-b",
            0.9,
            0.1,
            PairwiseChoice::A,
        )];
        let held_out_b = vec![active_held_out(
            "holdout",
            "holdout-a",
            "holdout-b",
            0.9,
            0.1,
            PairwiseChoice::B,
        )];
        let config = ActivePreferenceSessionConfig {
            max_queries: 2,
            max_cost_units: 2.0,
            prior_precision: 1.0,
        };

        let result_a = run_active_preference_session(
            &initial,
            "target-rater",
            &candidates,
            &held_out_a,
            config,
            AcquisitionStrategy::FisherDOptimal,
        )
        .unwrap();
        let result_b = run_active_preference_session(
            &initial,
            "target-rater",
            &candidates,
            &held_out_b,
            config,
            AcquisitionStrategy::FisherDOptimal,
        )
        .unwrap();

        let order_a: Vec<_> = result_a
            .selected_queries
            .iter()
            .map(|query| query.query_id.as_str())
            .collect();
        let order_b: Vec<_> = result_b
            .selected_queries
            .iter()
            .map(|query| query.query_id.as_str())
            .collect();
        assert_eq!(order_a, order_b);
        assert_ne!(
            result_a.checkpoints[0].held_out_metrics.accuracy,
            result_b.checkpoints[0].held_out_metrics.accuracy,
            "flipping the held-out label must change the outcome metric even when a 0.5 probability makes Brier symmetric"
        );
    }

    #[test]
    fn active_session_rejects_candidate_and_holdout_overlap() {
        let initial = TasteModelPairwiseAdapter::new();
        let candidates = vec![active_candidate(
            "shared",
            "item-a",
            "item-b",
            0.9,
            0.1,
            PairwiseChoice::A,
        )];
        let held_out = vec![active_held_out(
            "shared",
            "item-a",
            "item-b",
            0.9,
            0.1,
            PairwiseChoice::A,
        )];
        let result = run_active_preference_session(
            &initial,
            "target-rater",
            &candidates,
            &held_out,
            ActivePreferenceSessionConfig {
                max_queries: 1,
                max_cost_units: 1.0,
                prior_precision: 1.0,
            },
            AcquisitionStrategy::FisherDOptimal,
        );
        assert!(matches!(
            result,
            Err(ActivePreferenceSessionError::CandidateHeldOutOverlap { .. })
        ));
    }

    #[test]
    fn active_session_rejects_invalid_confidence_before_any_update() {
        let initial = TasteModelPairwiseAdapter::new();
        let mut candidate = active_candidate("q1", "q1-a", "q1-b", 0.9, 0.1, PairwiseChoice::A);
        candidate.confidence = f32::NAN;
        let held_out = vec![active_held_out(
            "h1",
            "h1-a",
            "h1-b",
            0.9,
            0.1,
            PairwiseChoice::A,
        )];
        let result = run_active_preference_session(
            &initial,
            "target-rater",
            &[candidate],
            &held_out,
            ActivePreferenceSessionConfig {
                max_queries: 1,
                max_cost_units: 1.0,
                prior_precision: 1.0,
            },
            AcquisitionStrategy::FisherDOptimal,
        );
        assert!(matches!(
            result,
            Err(ActivePreferenceSessionError::InvalidConfidence { .. })
        ));
        assert_eq!(initial.examples_seen(), 0);
    }
}
