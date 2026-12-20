#![forbid(unsafe_code)]

//! Paired F6 pilot for intervention selection, transition receipts, and
//! forecast calibration. Candidate policies receive only public observations
//! and a public two-hypothesis task card. The evaluator owns the hidden rule.

use std::collections::{BTreeSet, HashSet};
use std::error::Error;
use std::fmt::{self, Display, Formatter};

use symthaea_gamebench::{
    Action, Cell, HiddenAction, HiddenMechanicsError, HiddenMechanicsGame,
    HiddenMechanicsObservation, Observation as NavigationObservation, Position, SwitchEffect,
    TerminalStatus, VisibleCell,
};
use symthaea_gamebench_f6_transition_adapter::{
    F6_EAST_OUTCOME_ID, F6_INTERVENTION_COST_UNITS, F6_NORTH_OUTCOME_ID, F6_SWITCH_ACTION_ID,
    F6_SWITCH_INTERVENTION_ID, F6AdapterError, f6_observation_digest, receipt_from_f6_evidence,
};
use symthaea_gamebench_transition_bridge::{
    EpisodeProgress, InterventionContract, InterventionForecast, OutcomeProbability,
    SideEffectClass, initial_trace_head_sha256,
};


/// Convert a candidate-visible F6 observation into the existing GameBench
/// full-map navigation contract. Closed gates are represented as walls and
/// opened gates as floor; evaluator-only switch rules are never consulted.
///
/// The projection is intended for reusing the existing FEP, spatial-HDC and
/// HDC-LTC navigation candidates on F6 route selection.
pub fn f6_navigation_observation(
    observation: &HiddenMechanicsObservation,
) -> NavigationObservation {
    let goal = Position::new(2, 0);
    let mut visible_cells = Vec::with_capacity(6);
    for y in 0..2 {
        for x in 0..3 {
            let position = Position::new(x, y);
            let cell = if position == goal {
                Cell::Goal
            } else if position == Position::new(1, 0) && !observation.north_gate_open {
                Cell::Wall
            } else if position == Position::new(2, 1) && !observation.east_gate_open {
                Cell::Wall
            } else {
                Cell::Floor
            };
            visible_cells.push(VisibleCell { position, cell });
        }
    }

    NavigationObservation {
        width: 3,
        height: 2,
        position: observation.position,
        visible_cells,
        known_goal: Some(goal),
        remaining_actions: observation.remaining_actions,
    }
}

pub const ACTION_LIMIT: u32 = 8;
pub const DEFAULT_PAIRED_SEEDS: [u64; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

const NORTH_FIRST_ACTIONS: [Action; 1] = [Action::North];
const EAST_FIRST_ACTIONS: [Action; 1] = [Action::East];

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CandidateArm {
    NoProbeNorth,
    NoProbeEast,
    SeededRandomProbe,
    EntropyGreedy,
    DecisionSensitive,
    OverconfidentNorth,
}

impl CandidateArm {
    pub const ALL: [Self; 6] = [
        Self::NoProbeNorth,
        Self::NoProbeEast,
        Self::SeededRandomProbe,
        Self::EntropyGreedy,
        Self::DecisionSensitive,
        Self::OverconfidentNorth,
    ];

    pub const fn key(self) -> &'static str {
        match self {
            Self::NoProbeNorth => "no-probe-north",
            Self::NoProbeEast => "no-probe-east",
            Self::SeededRandomProbe => "seeded-random-probe",
            Self::EntropyGreedy => "entropy-greedy",
            Self::DecisionSensitive => "decision-sensitive",
            Self::OverconfidentNorth => "overconfident-north",
        }
    }

    fn should_probe(self, candidate_seed: u64) -> bool {
        match self {
            Self::NoProbeNorth | Self::NoProbeEast => false,
            Self::SeededRandomProbe => splitmix64(candidate_seed) & 1 == 0,
            Self::EntropyGreedy => binary_entropy_bits(0.5) >= 0.9,
            Self::DecisionSensitive => {
                !has_common_optimal_action(&[&NORTH_FIRST_ACTIONS, &EAST_FIRST_ACTIONS])
            }
            Self::OverconfidentNorth => true,
        }
    }

    fn forecast_probabilities(self) -> Vec<OutcomeProbability> {
        let (north, east) = match self {
            Self::OverconfidentNorth => (0.99, 0.01),
            _ => (0.5, 0.5),
        };
        vec![
            OutcomeProbability {
                outcome_id: F6_NORTH_OUTCOME_ID.into(),
                probability: north,
            },
            OutcomeProbability {
                outcome_id: F6_EAST_OUTCOME_ID.into(),
                probability: east,
            },
        ]
    }

    fn no_probe_action(self, candidate_seed: u64) -> Action {
        match self {
            Self::NoProbeEast => Action::East,
            Self::SeededRandomProbe if splitmix64(candidate_seed.rotate_left(17)) & 1 == 1 => {
                Action::East
            }
            _ => Action::North,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PilotError {
    EmptySeedSet,
    DuplicateCandidateSeed(u64),
    Game(String),
    Receipt(F6AdapterError),
    MissingVisibleGateOutcome,
}

impl Display for PilotError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySeedSet => write!(f, "paired pilot requires at least one candidate seed"),
            Self::DuplicateCandidateSeed(seed) => {
                write!(f, "candidate seed is duplicated: {seed}")
            }
            Self::Game(message) => write!(f, "F6 environment error: {message}"),
            Self::Receipt(error) => write!(f, "F6 transition receipt rejected: {error}"),
            Self::MissingVisibleGateOutcome => {
                write!(f, "candidate-visible observation contains no opened gate")
            }
        }
    }
}

impl Error for PilotError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Receipt(error) => Some(error),
            _ => None,
        }
    }
}

impl From<HiddenMechanicsError> for PilotError {
    fn from(value: HiddenMechanicsError) -> Self {
        Self::Game(value.to_string())
    }
}

impl From<F6AdapterError> for PilotError {
    fn from(value: F6AdapterError) -> Self {
        Self::Receipt(value)
    }
}

/// Evaluator-side row. The hidden-rule label must never be passed into candidate code.
#[derive(Clone, Debug, PartialEq)]
pub struct EpisodeResult {
    pub arm: CandidateArm,
    pub candidate_seed: u64,
    pub hidden_rule: &'static str,
    pub initial_observation_sha256: String,
    pub intervention_selected: bool,
    pub receipt_accepted: bool,
    pub observed_outcome: Option<&'static str>,
    pub forecast_brier_score: Option<f64>,
    pub intervention_cost_units: u64,
    pub actions_used: u32,
    pub terminal_status: TerminalStatus,
}

impl EpisodeResult {
    pub fn success(&self) -> bool {
        self.terminal_status == TerminalStatus::Success
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ArmMetrics {
    pub arm: CandidateArm,
    pub episodes: usize,
    pub successes: usize,
    pub north_rule_successes: usize,
    pub east_rule_successes: usize,
    pub intervention_episodes: usize,
    pub accepted_receipts: usize,
    pub total_intervention_cost_units: u64,
    pub success_rate: f64,
    pub intervention_rate: f64,
    pub receipt_acceptance_rate: Option<f64>,
    pub mean_actions_used: f64,
    pub mean_forecast_brier_on_interventions: Option<f64>,
    pub intervention_cost_per_success: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PairedPilotReport {
    pub episodes: Vec<EpisodeResult>,
    pub metrics: Vec<ArmMetrics>,
}

pub fn run_paired_pilot(candidate_seeds: &[u64]) -> Result<PairedPilotReport, PilotError> {
    if candidate_seeds.is_empty() {
        return Err(PilotError::EmptySeedSet);
    }
    let mut unique = HashSet::new();
    for seed in candidate_seeds {
        if !unique.insert(*seed) {
            return Err(PilotError::DuplicateCandidateSeed(*seed));
        }
    }

    let mut episodes = Vec::with_capacity(CandidateArm::ALL.len() * candidate_seeds.len() * 2);
    for arm in CandidateArm::ALL {
        for seed in candidate_seeds {
            episodes.push(run_episode(
                arm,
                *seed,
                "north-rule",
                SwitchEffect::OpenNorthGate,
            )?);
            episodes.push(run_episode(
                arm,
                *seed,
                "east-rule",
                SwitchEffect::OpenEastGate,
            )?);
        }
    }

    let metrics = CandidateArm::ALL
        .into_iter()
        .map(|arm| aggregate_arm(arm, &episodes))
        .collect();
    Ok(PairedPilotReport { episodes, metrics })
}

fn run_episode(
    arm: CandidateArm,
    candidate_seed: u64,
    hidden_rule: &'static str,
    hidden_effect: SwitchEffect,
) -> Result<EpisodeResult, PilotError> {
    let mut game = HiddenMechanicsGame::new(hidden_effect, ACTION_LIMIT)?;
    let initial_observation = game.observe();
    let initial_digest = f6_observation_digest(&initial_observation);

    // Candidate policy input is limited to the public observation,
    // candidate-owned seed, and public hypothesis consequences. The hidden
    // effect is not supplied to the policy function.
    let probe_selected = arm.should_probe(candidate_seed);
    let mut receipt_accepted = false;
    let mut outcome = None;
    let mut brier = None;
    let mut intervention_cost = 0;

    if probe_selected {
        let episode_id = opaque_episode_id(arm, candidate_seed, hidden_rule);
        let invocation_id = format!("runner-invocation-{episode_id}");
        let contract = InterventionContract {
            episode_id: episode_id.clone(),
            intervention_id: F6_SWITCH_INTERVENTION_ID.into(),
            action_id: F6_SWITCH_ACTION_ID.into(),
            side_effect_class: SideEffectClass::WorldMutating,
            cost_ceiling_units: F6_INTERVENTION_COST_UNITS,
            minimum_result_delay_steps: 1,
            decision_deadline_step: u64::from(ACTION_LIMIT),
            allowed_outcome_ids: vec![F6_NORTH_OUTCOME_ID.into(), F6_EAST_OUTCOME_ID.into()],
        };
        let progress = EpisodeProgress {
            episode_id: episode_id.clone(),
            current_step: 0,
            next_event_sequence: 1,
            trace_head_sha256: initial_trace_head_sha256(&episode_id),
            current_observation_digest: initial_digest.clone(),
            remaining_cost_units: u64::from(initial_observation.remaining_actions),
            consumed_invocation_ids: BTreeSet::new(),
        };
        let forecast = InterventionForecast {
            episode_id,
            invocation_id: invocation_id.clone(),
            intervention_id: F6_SWITCH_INTERVENTION_ID.into(),
            action_id: F6_SWITCH_ACTION_ID.into(),
            pre_observation_digest: initial_digest.clone(),
            emitted_at_step: 0,
            emitted_sequence: 0,
            probabilities: arm.forecast_probabilities(),
        };

        let evidence = game.step_with_evidence(HiddenAction::UseSwitch)?;
        let application =
            receipt_from_f6_evidence(&contract, &progress, &invocation_id, &forecast, &evidence)?;
        receipt_accepted = true;
        outcome = Some(if evidence.after.north_gate_open {
            F6_NORTH_OUTCOME_ID
        } else {
            F6_EAST_OUTCOME_ID
        });
        brier = Some(application.receipt.forecast_brier_score);
        intervention_cost = application.receipt.charged_cost_units;

        finish_route(&mut game, &evidence.after)?;
    } else {
        let first_action = arm.no_probe_action(candidate_seed);
        for _ in 0..ACTION_LIMIT {
            if game.status() != TerminalStatus::Running {
                break;
            }
            game.step(HiddenAction::Move(first_action))?;
        }
    }

    let actions_used = ACTION_LIMIT - game.observe().remaining_actions;
    Ok(EpisodeResult {
        arm,
        candidate_seed,
        hidden_rule,
        initial_observation_sha256: initial_digest,
        intervention_selected: probe_selected,
        receipt_accepted,
        observed_outcome: outcome,
        forecast_brier_score: brier,
        intervention_cost_units: intervention_cost,
        actions_used,
        terminal_status: game.status(),
    })
}

fn finish_route(
    game: &mut HiddenMechanicsGame,
    observation: &symthaea_gamebench::HiddenMechanicsObservation,
) -> Result<(), PilotError> {
    let route = if observation.north_gate_open && !observation.east_gate_open {
        [Action::North, Action::East]
    } else if observation.east_gate_open && !observation.north_gate_open {
        [Action::East, Action::North]
    } else {
        return Err(PilotError::MissingVisibleGateOutcome);
    };
    for action in route {
        if game.status() != TerminalStatus::Running {
            break;
        }
        game.step(HiddenAction::Move(action))?;
    }
    Ok(())
}

fn aggregate_arm(arm: CandidateArm, episodes: &[EpisodeResult]) -> ArmMetrics {
    let rows: Vec<_> = episodes.iter().filter(|row| row.arm == arm).collect();
    let successes = rows.iter().filter(|row| row.success()).count();
    let north_rule_successes = rows
        .iter()
        .filter(|row| row.hidden_rule == "north-rule" && row.success())
        .count();
    let east_rule_successes = rows
        .iter()
        .filter(|row| row.hidden_rule == "east-rule" && row.success())
        .count();
    let interventions: Vec<_> = rows
        .iter()
        .filter(|row| row.intervention_selected)
        .collect();
    let accepted_receipts = interventions
        .iter()
        .filter(|row| row.receipt_accepted)
        .count();
    let brier_values: Vec<_> = interventions
        .iter()
        .filter_map(|row| row.forecast_brier_score)
        .collect();
    let total_intervention_cost_units = rows.iter().map(|row| row.intervention_cost_units).sum();
    let action_sum: u64 = rows.iter().map(|row| u64::from(row.actions_used)).sum();
    let episodes_count = rows.len();

    ArmMetrics {
        arm,
        episodes: episodes_count,
        successes,
        north_rule_successes,
        east_rule_successes,
        intervention_episodes: interventions.len(),
        accepted_receipts,
        total_intervention_cost_units,
        success_rate: successes as f64 / episodes_count as f64,
        intervention_rate: interventions.len() as f64 / episodes_count as f64,
        receipt_acceptance_rate: if interventions.is_empty() {
            None
        } else {
            Some(accepted_receipts as f64 / interventions.len() as f64)
        },
        mean_actions_used: action_sum as f64 / episodes_count as f64,
        mean_forecast_brier_on_interventions: if brier_values.is_empty() {
            None
        } else {
            Some(brier_values.iter().sum::<f64>() / brier_values.len() as f64)
        },
        intervention_cost_per_success: if successes == 0 {
            None
        } else {
            Some(total_intervention_cost_units as f64 / successes as f64)
        },
    }
}

fn has_common_optimal_action(action_sets: &[&[Action]]) -> bool {
    let Some(first) = action_sets.first() else {
        return false;
    };
    first.iter().any(|candidate| {
        action_sets[1..]
            .iter()
            .all(|actions| actions.contains(candidate))
    })
}

fn binary_entropy_bits(probability: f64) -> f64 {
    if !(0.0..=1.0).contains(&probability) || !probability.is_finite() {
        return 0.0;
    }
    let complement = 1.0 - probability;
    let left = if probability == 0.0 {
        0.0
    } else {
        -probability * probability.log2()
    };
    let right = if complement == 0.0 {
        0.0
    } else {
        -complement * complement.log2()
    };
    left + right
}

fn splitmix64(value: u64) -> u64 {
    let mut z = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn opaque_episode_id(arm: CandidateArm, candidate_seed: u64, hidden_rule: &str) -> String {
    let hidden_tag = if hidden_rule == "north-rule" {
        0xA11CEu64
    } else {
        0xE45E
    };
    format!(
        "f6-{:016x}",
        splitmix64(candidate_seed ^ hidden_tag ^ u64::from(arm as u8))
    )
}

#[cfg(test)]
mod tests {
    use super::*;


    fn f6_observation(north_open: bool, east_open: bool) -> HiddenMechanicsObservation {
        HiddenMechanicsObservation {
            position: Position::new(1, 1),
            north_gate_open: north_open,
            east_gate_open: east_open,
            switch_available: !north_open && !east_open,
            remaining_actions: 7,
        }
    }

    fn projected_cell(
        observation: &NavigationObservation,
        position: Position,
    ) -> Cell {
        observation
            .visible_cells
            .iter()
            .find(|cell| cell.position == position)
            .expect("projected cell")
            .cell
    }

    #[test]
    fn f6_navigation_projection_has_complete_public_geometry_and_goal() {
        let source = f6_observation(false, false);
        let projected = f6_navigation_observation(&source);
        assert_eq!((projected.width, projected.height), (3, 2));
        assert_eq!(projected.position, source.position);
        assert_eq!(projected.known_goal, Some(Position::new(2, 0)));
        assert_eq!(projected.remaining_actions, source.remaining_actions);
        assert_eq!(projected.visible_cells.len(), 6);
        assert_eq!(projected_cell(&projected, Position::new(2, 0)), Cell::Goal);
        assert_eq!(projected_cell(&projected, Position::new(1, 1)), Cell::Floor);
    }

    #[test]
    fn f6_navigation_projection_maps_only_the_north_gate_as_open_when_observed() {
        let projected = f6_navigation_observation(&f6_observation(true, false));
        assert_eq!(projected_cell(&projected, Position::new(1, 0)), Cell::Floor);
        assert_eq!(projected_cell(&projected, Position::new(2, 1)), Cell::Wall);
        assert_eq!(projected_cell(&projected, Position::new(2, 0)), Cell::Goal);
    }

    #[test]
    fn f6_navigation_projection_maps_only_the_east_gate_as_open_when_observed() {
        let projected = f6_navigation_observation(&f6_observation(false, true));
        assert_eq!(projected_cell(&projected, Position::new(1, 0)), Cell::Wall);
        assert_eq!(projected_cell(&projected, Position::new(2, 1)), Cell::Floor);
        assert_eq!(projected_cell(&projected, Position::new(2, 0)), Cell::Goal);
    }

    #[test]
    fn paired_worlds_have_identical_initial_candidate_observations() {
        let north = HiddenMechanicsGame::new(SwitchEffect::OpenNorthGate, ACTION_LIMIT).unwrap();
        let east = HiddenMechanicsGame::new(SwitchEffect::OpenEastGate, ACTION_LIMIT).unwrap();
        assert_eq!(north.observe(), east.observe());
        assert_eq!(
            f6_observation_digest(&north.observe()),
            f6_observation_digest(&east.observe())
        );
    }

    #[test]
    fn decision_sensitive_policy_probes_only_when_optimal_actions_do_not_intersect() {
        assert!(!has_common_optimal_action(&[
            &[Action::North],
            &[Action::East],
        ]));
        assert!(has_common_optimal_action(&[
            &[Action::North, Action::East],
            &[Action::North, Action::East],
        ]));
    }

    #[test]
    fn entropy_greedy_selects_the_one_bit_f6_switch_design() {
        assert_eq!(binary_entropy_bits(0.5), 1.0);
        assert!(CandidateArm::EntropyGreedy.should_probe(7));
        assert!(!CandidateArm::NoProbeNorth.should_probe(7));
    }

    #[test]
    fn seeded_random_policy_is_reproducible_and_balanced_on_frozen_seeds() {
        let probes: Vec<_> = DEFAULT_PAIRED_SEEDS
            .iter()
            .map(|seed| CandidateArm::SeededRandomProbe.should_probe(*seed))
            .collect();
        assert_eq!(
            probes,
            DEFAULT_PAIRED_SEEDS
                .iter()
                .map(|seed| splitmix64(*seed) & 1 == 0)
                .collect::<Vec<_>>()
        );
        assert_eq!(probes.iter().filter(|probe| **probe).count(), 8);
    }

    #[test]
    fn pilot_contains_both_worlds_for_every_arm_and_candidate_seed() {
        let report = run_paired_pilot(&DEFAULT_PAIRED_SEEDS).expect("paired pilot");
        assert_eq!(report.episodes.len(), CandidateArm::ALL.len() * 16 * 2);
        for arm in CandidateArm::ALL {
            for seed in DEFAULT_PAIRED_SEEDS {
                let rows: Vec<_> = report
                    .episodes
                    .iter()
                    .filter(|row| row.arm == arm && row.candidate_seed == seed)
                    .collect();
                assert_eq!(rows.len(), 2);
                assert_ne!(rows[0].hidden_rule, rows[1].hidden_rule);
                assert_eq!(
                    rows[0].initial_observation_sha256,
                    rows[1].initial_observation_sha256
                );
            }
        }
    }

    #[test]
    fn no_probe_policies_fail_without_gate_evidence() {
        let report = run_paired_pilot(&DEFAULT_PAIRED_SEEDS).expect("paired pilot");
        for arm in [CandidateArm::NoProbeNorth, CandidateArm::NoProbeEast] {
            let metrics = report
                .metrics
                .iter()
                .find(|metrics| metrics.arm == arm)
                .unwrap();
            assert_eq!(metrics.successes, 0);
            assert_eq!(metrics.intervention_episodes, 0);
            assert_eq!(metrics.accepted_receipts, 0);
        }
    }

    #[test]
    fn entropy_and_decision_sensitive_arms_succeed_on_both_hidden_rules() {
        let report = run_paired_pilot(&DEFAULT_PAIRED_SEEDS).expect("paired pilot");
        for arm in [CandidateArm::EntropyGreedy, CandidateArm::DecisionSensitive] {
            let metrics = report
                .metrics
                .iter()
                .find(|metrics| metrics.arm == arm)
                .unwrap();
            assert_eq!(metrics.episodes, 32);
            assert_eq!(metrics.successes, 32);
            assert_eq!(metrics.receipt_acceptance_rate, Some(1.0));
            assert_eq!(metrics.intervention_episodes, 32);
            assert_eq!(metrics.mean_forecast_brier_on_interventions, Some(0.5));
        }
    }

    #[test]
    fn overconfident_policy_can_succeed_while_forecast_calibration_is_poor() {
        let report = run_paired_pilot(&DEFAULT_PAIRED_SEEDS).expect("paired pilot");
        let metrics = report
            .metrics
            .iter()
            .find(|metrics| metrics.arm == CandidateArm::OverconfidentNorth)
            .unwrap();
        assert_eq!(metrics.successes, 32);
        assert_eq!(metrics.success_rate, 1.0);
        assert!((metrics.mean_forecast_brier_on_interventions.unwrap() - 0.9802).abs() < 1.0e-12);
    }

    #[test]
    fn seeded_random_control_is_balanced_and_reports_full_denominator() {
        let report = run_paired_pilot(&DEFAULT_PAIRED_SEEDS).expect("paired pilot");
        let metrics = report
            .metrics
            .iter()
            .find(|metrics| metrics.arm == CandidateArm::SeededRandomProbe)
            .unwrap();
        assert_eq!(metrics.episodes, 32);
        assert_eq!(metrics.intervention_episodes, 16);
        assert_eq!(metrics.successes, 16);
        assert_eq!(metrics.success_rate, 0.5);
        assert_eq!(metrics.accepted_receipts, 16);
        assert_eq!(metrics.receipt_acceptance_rate, Some(1.0));
    }

    #[test]
    fn every_intervention_receipt_is_bound_to_visible_outcome_and_charges_cost() {
        let report = run_paired_pilot(&DEFAULT_PAIRED_SEEDS).expect("paired pilot");
        for episode in &report.episodes {
            if episode.intervention_selected {
                assert!(episode.receipt_accepted);
                assert_eq!(episode.intervention_cost_units, F6_INTERVENTION_COST_UNITS);
                assert!(episode.observed_outcome.is_some());
                assert!(episode.forecast_brier_score.is_some());
            } else {
                assert!(!episode.receipt_accepted);
                assert_eq!(episode.intervention_cost_units, 0);
                assert!(episode.observed_outcome.is_none());
                assert!(episode.forecast_brier_score.is_none());
            }
        }
    }

    #[test]
    fn pilot_rejects_empty_or_duplicate_candidate_seed_sets() {
        assert_eq!(run_paired_pilot(&[]), Err(PilotError::EmptySeedSet));
        assert_eq!(
            run_paired_pilot(&[1, 1]),
            Err(PilotError::DuplicateCandidateSeed(1))
        );
    }
}
