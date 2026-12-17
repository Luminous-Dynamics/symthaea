//! Exact finite history-conditional evidence updates.
//!
//! This evaluator-side primitive uses P(y_t | state, exact ordered history).
//! It deliberately has no fallback to marginal likelihood multiplication.
//! It does not change the existing CandidateEvaluator or grant action authority.

use crate::{ObservedSignal, StateModel};
use std::collections::{BTreeMap, BTreeSet};

const TOL: f64 = 1.0e-9;
const MAX_STATES: usize = 256;
const MAX_ROWS: usize = 10_000;
const MAX_DEPTH: usize = 10_000;
const MAX_OUTCOMES: usize = 10_000;
const MAX_TOTAL_PREFIX_SIGNALS: usize = 500_000;
const MAX_TOTAL_OUTCOME_CELLS: usize = 100_000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HistoryConditionalRow {
    pub channel_id: String,
    /// Exact ordered observations available before this measurement.
    pub history_prefix: Vec<ObservedSignal>,
    pub outcomes: Vec<HistoryOutcomeLikelihood>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HistoryOutcomeLikelihood {
    pub outcome_id: String,
    /// P(outcome | hidden state, exact history prefix).
    pub probability_by_state: BTreeMap<String, f64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct HistoryConditionalEvidenceModel {
    pub rows: Vec<HistoryConditionalRow>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HistoryPosterior {
    pub posterior_by_state: BTreeMap<String, f64>,
    pub log_likelihood_by_state: BTreeMap<String, f64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HistoryEvidenceError {
    EmptyStates,
    TooManyStates(usize),
    TooManyRows(usize),
    TooDeepHistory(usize),
    TooManyPrefixSignals(usize),
    TooManyOutcomeCells(usize),
    EmptyIdentifier(&'static str),
    DuplicateState(String),
    DuplicateRow {
        channel_id: String,
        history_len: usize,
    },
    DuplicateOutcome {
        channel_id: String,
        outcome_id: String,
    },
    UnknownState {
        channel_id: String,
        outcome_id: String,
        state_id: String,
    },
    MissingStateProbability {
        channel_id: String,
        outcome_id: String,
        state_id: String,
    },
    InvalidProbability {
        field: String,
    },
    ProbabilityMassNotNormalized {
        channel_id: String,
        state_id: String,
    },
    TooManyOutcomes {
        channel_id: String,
        count: usize,
    },
    UnmodeledHistory {
        step: usize,
        channel_id: String,
        history_len: usize,
    },
    UnknownOutcome {
        step: usize,
        channel_id: String,
        outcome_id: String,
    },
    ZeroLikelihood {
        step: usize,
    },
    NumericalFailure(&'static str),
}

fn key(row: &HistoryConditionalRow) -> (String, Vec<(String, String)>) {
    (
        row.channel_id.clone(),
        row.history_prefix
            .iter()
            .map(|s| (s.channel_id.clone(), s.outcome_id.clone()))
            .collect(),
    )
}

fn valid_probability(value: f64) -> bool {
    value.is_finite() && (0.0..=1.0).contains(&value)
}

impl std::fmt::Display for HistoryEvidenceError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for HistoryEvidenceError {}

impl HistoryConditionalEvidenceModel {
    pub fn validate(&self, states: &[StateModel]) -> Result<(), HistoryEvidenceError> {
        if states.is_empty() {
            return Err(HistoryEvidenceError::EmptyStates);
        }
        if states.len() > MAX_STATES {
            return Err(HistoryEvidenceError::TooManyStates(states.len()));
        }
        if self.rows.len() > MAX_ROWS {
            return Err(HistoryEvidenceError::TooManyRows(self.rows.len()));
        }

        let mut state_ids = BTreeSet::new();
        let mut prior_sum = 0.0;
        for state in states {
            if state.state_id.trim().is_empty() {
                return Err(HistoryEvidenceError::EmptyIdentifier("state"));
            }
            if !state_ids.insert(state.state_id.as_str()) {
                return Err(HistoryEvidenceError::DuplicateState(state.state_id.clone()));
            }
            if !valid_probability(state.prior_probability) {
                return Err(HistoryEvidenceError::InvalidProbability {
                    field: format!("prior.{}", state.state_id),
                });
            }
            prior_sum += state.prior_probability;
        }
        if !prior_sum.is_finite() || (prior_sum - 1.0).abs() > TOL {
            return Err(HistoryEvidenceError::NumericalFailure(
                "prior mass is not normalized",
            ));
        }

        let mut keys = BTreeSet::new();
        let mut total_prefix_signals = 0usize;
        let mut total_outcome_cells = 0usize;
        for row in &self.rows {
            if row.channel_id.trim().is_empty() {
                return Err(HistoryEvidenceError::EmptyIdentifier("channel"));
            }
            if row.history_prefix.len() > MAX_DEPTH {
                return Err(HistoryEvidenceError::TooDeepHistory(
                    row.history_prefix.len(),
                ));
            }
            total_prefix_signals = total_prefix_signals.saturating_add(row.history_prefix.len());
            if total_prefix_signals > MAX_TOTAL_PREFIX_SIGNALS {
                return Err(HistoryEvidenceError::TooManyPrefixSignals(
                    total_prefix_signals,
                ));
            }
            if !keys.insert(key(row)) {
                return Err(HistoryEvidenceError::DuplicateRow {
                    channel_id: row.channel_id.clone(),
                    history_len: row.history_prefix.len(),
                });
            }
            for signal in &row.history_prefix {
                if signal.channel_id.trim().is_empty() || signal.outcome_id.trim().is_empty() {
                    return Err(HistoryEvidenceError::EmptyIdentifier("history signal"));
                }
            }
            if row.outcomes.is_empty() || row.outcomes.len() > MAX_OUTCOMES {
                return Err(HistoryEvidenceError::TooManyOutcomes {
                    channel_id: row.channel_id.clone(),
                    count: row.outcomes.len(),
                });
            }
            let row_outcome_cells = row.outcomes.len().saturating_mul(states.len());
            total_outcome_cells = total_outcome_cells.saturating_add(row_outcome_cells);
            if total_outcome_cells > MAX_TOTAL_OUTCOME_CELLS {
                return Err(HistoryEvidenceError::TooManyOutcomeCells(
                    total_outcome_cells,
                ));
            }
            let mut outcome_ids = BTreeSet::new();
            for outcome in &row.outcomes {
                if outcome.outcome_id.trim().is_empty() {
                    return Err(HistoryEvidenceError::EmptyIdentifier("outcome"));
                }
                if !outcome_ids.insert(outcome.outcome_id.as_str()) {
                    return Err(HistoryEvidenceError::DuplicateOutcome {
                        channel_id: row.channel_id.clone(),
                        outcome_id: outcome.outcome_id.clone(),
                    });
                }
                for state_id in outcome.probability_by_state.keys() {
                    if !state_ids.contains(state_id.as_str()) {
                        return Err(HistoryEvidenceError::UnknownState {
                            channel_id: row.channel_id.clone(),
                            outcome_id: outcome.outcome_id.clone(),
                            state_id: state_id.clone(),
                        });
                    }
                }
            }
            for state in states {
                let mut sum = 0.0;
                for outcome in &row.outcomes {
                    let p = outcome
                        .probability_by_state
                        .get(&state.state_id)
                        .copied()
                        .ok_or_else(|| HistoryEvidenceError::MissingStateProbability {
                            channel_id: row.channel_id.clone(),
                            outcome_id: outcome.outcome_id.clone(),
                            state_id: state.state_id.clone(),
                        })?;
                    if !valid_probability(p) {
                        return Err(HistoryEvidenceError::InvalidProbability {
                            field: format!(
                                "{}.{}.{}",
                                row.channel_id, outcome.outcome_id, state.state_id
                            ),
                        });
                    }
                    sum += p;
                }
                if !sum.is_finite() || (sum - 1.0).abs() > TOL {
                    return Err(HistoryEvidenceError::ProbabilityMassNotNormalized {
                        channel_id: row.channel_id.clone(),
                        state_id: state.state_id.clone(),
                    });
                }
            }
        }
        Ok(())
    }
}

/// Recompute P(state | observations) using exact ordered-history likelihoods.
///
/// Missing conditional rows and impossible histories return typed errors;
/// they never trigger a conditional-independence or marginal-likelihood fallback.
/// The computation stays in log space to support long low-probability histories.
pub fn posterior_after_history(
    states: &[StateModel],
    observations: &[ObservedSignal],
    model: &HistoryConditionalEvidenceModel,
) -> Result<HistoryPosterior, HistoryEvidenceError> {
    model.validate(states)?;
    if observations.len() > MAX_DEPTH {
        return Err(HistoryEvidenceError::TooDeepHistory(observations.len()));
    }

    let mut log_likelihoods: BTreeMap<String, f64> =
        states.iter().map(|s| (s.state_id.clone(), 0.0)).collect();

    for (step, observed) in observations.iter().enumerate() {
        if observed.channel_id.trim().is_empty() || observed.outcome_id.trim().is_empty() {
            return Err(HistoryEvidenceError::EmptyIdentifier("observed signal"));
        }
        let prefix = &observations[..step];
        let row = model
            .rows
            .iter()
            .find(|r| r.channel_id == observed.channel_id && r.history_prefix.as_slice() == prefix)
            .ok_or_else(|| HistoryEvidenceError::UnmodeledHistory {
                step,
                channel_id: observed.channel_id.clone(),
                history_len: prefix.len(),
            })?;
        let outcome = row
            .outcomes
            .iter()
            .find(|o| o.outcome_id == observed.outcome_id)
            .ok_or_else(|| HistoryEvidenceError::UnknownOutcome {
                step,
                channel_id: observed.channel_id.clone(),
                outcome_id: observed.outcome_id.clone(),
            })?;

        for state in states {
            let p = outcome.probability_by_state[&state.state_id];
            let increment = if p == 0.0 { f64::NEG_INFINITY } else { p.ln() };
            let current = log_likelihoods[&state.state_id];
            log_likelihoods.insert(state.state_id.clone(), current + increment);
        }
        if !log_likelihoods.values().any(|v| v.is_finite()) {
            return Err(HistoryEvidenceError::ZeroLikelihood { step });
        }
    }

    let log_weights: BTreeMap<String, f64> = states
        .iter()
        .map(|state| {
            let prior_log = if state.prior_probability == 0.0 {
                f64::NEG_INFINITY
            } else {
                state.prior_probability.ln()
            };
            (
                state.state_id.clone(),
                prior_log + log_likelihoods[&state.state_id],
            )
        })
        .collect();

    let max_log_weight = log_weights
        .values()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    if !max_log_weight.is_finite() {
        return Err(HistoryEvidenceError::ZeroLikelihood {
            step: observations.len().saturating_sub(1),
        });
    }
    let scaled_sum: f64 = log_weights
        .values()
        .filter(|v| v.is_finite())
        .map(|v| (*v - max_log_weight).exp())
        .sum();
    if !scaled_sum.is_finite() || scaled_sum <= 0.0 {
        return Err(HistoryEvidenceError::NumericalFailure(
            "log-sum-exp normalization failed",
        ));
    }
    let log_normalizer = max_log_weight + scaled_sum.ln();
    let posterior_by_state = log_weights
        .iter()
        .map(|(id, weight)| {
            let p = if weight.is_finite() {
                (*weight - log_normalizer).exp()
            } else {
                0.0
            };
            (id.clone(), p)
        })
        .collect();

    Ok(HistoryPosterior {
        posterior_by_state,
        log_likelihood_by_state: log_likelihoods,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn states() -> Vec<StateModel> {
        vec![
            StateModel {
                state_id: "A".into(),
                prior_probability: 0.5,
                decision_loss: BTreeMap::new(),
            },
            StateModel {
                state_id: "B".into(),
                prior_probability: 0.5,
                decision_loss: BTreeMap::new(),
            },
        ]
    }
    fn signal(channel: &str, outcome: &str) -> ObservedSignal {
        ObservedSignal {
            channel_id: channel.into(),
            outcome_id: outcome.into(),
        }
    }
    fn outcome(id: &str, a: f64, b: f64) -> HistoryOutcomeLikelihood {
        HistoryOutcomeLikelihood {
            outcome_id: id.into(),
            probability_by_state: BTreeMap::from([("A".into(), a), ("B".into(), b)]),
        }
    }

    #[test]
    fn copied_report_does_not_double_count() {
        let first = signal("source", "positive");
        let model = HistoryConditionalEvidenceModel {
            rows: vec![
                HistoryConditionalRow {
                    channel_id: "source".into(),
                    history_prefix: vec![],
                    outcomes: vec![outcome("positive", 0.9, 0.1), outcome("negative", 0.1, 0.9)],
                },
                HistoryConditionalRow {
                    channel_id: "mirror".into(),
                    history_prefix: vec![first.clone()],
                    outcomes: vec![outcome("positive", 1.0, 1.0), outcome("negative", 0.0, 0.0)],
                },
            ],
        };
        let posterior =
            posterior_after_history(&states(), &[first, signal("mirror", "positive")], &model)
                .unwrap();
        assert!((posterior.posterior_by_state["A"] - 0.9).abs() < 1e-12);
        assert!((posterior.posterior_by_state["B"] - 0.1).abs() < 1e-12);
        let naive = 0.9_f64.powi(2) / (0.9_f64.powi(2) + 0.1_f64.powi(2));
        assert!(naive > posterior.posterior_by_state["A"] + 0.08);
    }

    #[test]
    fn fresh_conditional_probe_updates_belief() {
        let first = signal("passive", "ambiguous");
        let model = HistoryConditionalEvidenceModel {
            rows: vec![
                HistoryConditionalRow {
                    channel_id: "passive".into(),
                    history_prefix: vec![],
                    outcomes: vec![outcome("ambiguous", 1.0, 1.0)],
                },
                HistoryConditionalRow {
                    channel_id: "probe".into(),
                    history_prefix: vec![first.clone()],
                    outcomes: vec![
                        outcome("supports_A", 0.9, 0.1),
                        outcome("supports_B", 0.1, 0.9),
                    ],
                },
            ],
        };
        let posterior =
            posterior_after_history(&states(), &[first, signal("probe", "supports_A")], &model)
                .unwrap();
        assert!((posterior.posterior_by_state["A"] - 0.9).abs() < 1e-12);
    }

    #[test]
    fn unmodeled_history_fails_closed() {
        let model = HistoryConditionalEvidenceModel {
            rows: vec![HistoryConditionalRow {
                channel_id: "source".into(),
                history_prefix: vec![],
                outcomes: vec![outcome("positive", 0.9, 0.1), outcome("negative", 0.1, 0.9)],
            }],
        };
        let result = posterior_after_history(
            &states(),
            &[signal("source", "positive"), signal("mirror", "positive")],
            &model,
        );
        assert!(matches!(
            result,
            Err(HistoryEvidenceError::UnmodeledHistory { step: 1, .. })
        ));
    }

    #[test]
    fn duplicate_condition_is_rejected() {
        let row = HistoryConditionalRow {
            channel_id: "source".into(),
            history_prefix: vec![],
            outcomes: vec![outcome("positive", 0.9, 0.1), outcome("negative", 0.1, 0.9)],
        };
        let model = HistoryConditionalEvidenceModel {
            rows: vec![row.clone(), row],
        };
        assert!(matches!(
            model.validate(&states()),
            Err(HistoryEvidenceError::DuplicateRow { .. })
        ));
    }

    #[test]
    fn probability_mass_must_normalize() {
        let model = HistoryConditionalEvidenceModel {
            rows: vec![HistoryConditionalRow {
                channel_id: "source".into(),
                history_prefix: vec![],
                outcomes: vec![outcome("positive", 0.9, 0.1), outcome("negative", 0.2, 0.8)],
            }],
        };
        assert!(matches!(
            model.validate(&states()),
            Err(HistoryEvidenceError::ProbabilityMassNotNormalized { .. })
        ));
    }

    #[test]
    fn impossible_sequence_is_typed() {
        let model = HistoryConditionalEvidenceModel {
            rows: vec![HistoryConditionalRow {
                channel_id: "source".into(),
                history_prefix: vec![],
                outcomes: vec![outcome("impossible", 0.0, 0.0), outcome("other", 1.0, 1.0)],
            }],
        };
        assert!(matches!(
            posterior_after_history(&states(), &[signal("source", "impossible")], &model),
            Err(HistoryEvidenceError::ZeroLikelihood { step: 0 })
        ));
    }

    #[test]
    fn shared_noise_conditional_law_avoids_false_corroboration() {
        let first_positive = signal("sensor_1", "positive");
        let first_negative = signal("sensor_1", "negative");
        let model = HistoryConditionalEvidenceModel {
            rows: vec![
                HistoryConditionalRow {
                    channel_id: "sensor_1".into(),
                    history_prefix: vec![],
                    outcomes: vec![
                        outcome("positive", 0.8, 0.2),
                        outcome("negative", 0.2, 0.8),
                    ],
                },
                HistoryConditionalRow {
                    channel_id: "sensor_2".into(),
                    history_prefix: vec![first_positive.clone()],
                    // Given the shared positive disturbance, the second
                    // sensor is equally likely under A and B.
                    outcomes: vec![
                        outcome("positive", 0.75, 0.75),
                        outcome("negative", 0.25, 0.25),
                    ],
                },
                HistoryConditionalRow {
                    channel_id: "sensor_2".into(),
                    history_prefix: vec![first_negative],
                    outcomes: vec![
                        outcome("positive", 0.25, 0.25),
                        outcome("negative", 0.75, 0.75),
                    ],
                },
            ],
        };

        let posterior = posterior_after_history(
            &states(),
            &[
                first_positive,
                signal("sensor_2", "positive"),
            ],
            &model,
        )
        .unwrap();

        // The second result is correlated with the first but adds no
        // information about A vs B after conditioning on the first.
        assert!((posterior.posterior_by_state["A"] - 0.8).abs() < 1e-12);
        assert!((posterior.posterior_by_state["B"] - 0.2).abs() < 1e-12);

        // Naive multiplication of the two marginal likelihoods would inflate
        // P(A) to 0.8813559, despite the common-mode dependence.
        let naive_a = (0.8_f64 * 0.65) / (0.8_f64 * 0.65 + 0.2_f64 * 0.35);
        assert!(naive_a > posterior.posterior_by_state["A"] + 0.08);
    }

    #[test]
    fn history_order_is_part_of_the_key() {
        let a = signal("a", "x");
        let b = signal("b", "y");
        let model = HistoryConditionalEvidenceModel {
            rows: vec![
                HistoryConditionalRow {
                    channel_id: "a".into(),
                    history_prefix: vec![],
                    outcomes: vec![outcome("x", 1.0, 1.0)],
                },
                HistoryConditionalRow {
                    channel_id: "b".into(),
                    history_prefix: vec![a.clone()],
                    outcomes: vec![outcome("y", 1.0, 1.0)],
                },
            ],
        };
        assert!(posterior_after_history(&states(), &[a, b.clone()], &model).is_ok());
        assert!(matches!(
            posterior_after_history(&states(), &[b, signal("a", "x")], &model),
            Err(HistoryEvidenceError::UnmodeledHistory { .. })
        ));
    }

    #[test]
    fn long_histories_remain_stable_in_log_space() {
        let observations: Vec<_> = (0..700).map(|i| signal(&format!("s-{i}"), "yes")).collect();
        let rows: Vec<_> = (0..700)
            .map(|i| HistoryConditionalRow {
                channel_id: format!("s-{i}"),
                history_prefix: observations[..i].to_vec(),
                outcomes: vec![outcome("yes", 0.01, 0.001), outcome("no", 0.99, 0.999)],
            })
            .collect();
        let model = HistoryConditionalEvidenceModel { rows };
        let posterior = posterior_after_history(&states(), &observations, &model).unwrap();
        assert!(posterior.log_likelihood_by_state["A"].is_finite());
        assert!(posterior.posterior_by_state["A"] > 0.999_999);
    }
}
