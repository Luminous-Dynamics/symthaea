//! Real Symthaea cognitive-loop adapter for GameBench F6.
//!
//! The adapter invokes the public CognitiveLoopService for each observation,
//! records its cognitive telemetry, and uses a declared action-readout layer.
//! Symthaea's internal reasoning-plan action index is telemetry only: it is not
//! silently mapped to GameBench's unrelated HiddenAction enum.

use std::collections::{HashSet, VecDeque};
use std::error::Error;
use std::fmt::{Display, Formatter};
use std::time::Instant;

use symthaea::cognitive_loop::{
    ActionHint, CognitiveLoopBuilder, CognitiveLoopService, TemporalBackend,
};
use symthaea_gamebench::{
    Action, CandidateDecision, CandidateEpistemicClaim, CandidateFeedback, CandidateInput,
    CandidateTaskOntology, HiddenAction, HiddenMechanicsObservation, InteractiveCandidate,
    Position,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SymthaeaActionReadoutSource {
    CognitiveExploreHint,
    CognitiveSeekInputHint,
    CognitiveSurpriseSignal,
    CognitiveUntrustedPrediction,
    CognitiveConservativeNoProbe,
    VisibleNorthGateRouter,
    VisibleEastGateRouter,
    OpenWorldNoRouteFallback,
    NoRouteReadoutFallback,
}

impl SymthaeaActionReadoutSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CognitiveExploreHint => "cognitive_explore_hint",
            Self::CognitiveSeekInputHint => "cognitive_seek_input_hint",
            Self::CognitiveSurpriseSignal => "cognitive_surprise_signal",
            Self::CognitiveUntrustedPrediction => "cognitive_untrusted_prediction",
            Self::CognitiveConservativeNoProbe => "cognitive_conservative_no_probe",
            Self::VisibleNorthGateRouter => "visible_north_gate_router",
            Self::VisibleEastGateRouter => "visible_east_gate_router",
            Self::OpenWorldNoRouteFallback => "open_world_no_route_fallback",
            Self::NoRouteReadoutFallback => "no_route_readout_fallback",
        }
    }
}

/// Explicit adapter policy. These thresholds belong to the readout layer, not
/// to Symthaea's internal model, and must be frozen before matched evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct SymthaeaF6ReadoutPolicy {
    pub minimum_exploration_urge: f32,
    pub explore_hint_triggers_intervention: bool,
    pub seek_input_triggers_intervention: bool,
    pub surprise_triggers_intervention: bool,
    pub untrusted_prediction_triggers_intervention: bool,
}

impl Default for SymthaeaF6ReadoutPolicy {
    fn default() -> Self {
        Self {
            minimum_exploration_urge: 0.35,
            explore_hint_triggers_intervention: true,
            seek_input_triggers_intervention: true,
            surprise_triggers_intervention: true,
            untrusted_prediction_triggers_intervention: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SymthaeaCycleTelemetry {
    pub cycle_index: u64,
    pub prediction_error: f32,
    pub reasoning_confidence: f32,
    pub reasoning_plan_confidence: f32,
    /// Raw Symthaea planner index. It is not translated to a GameBench action.
    pub reasoning_plan_action_raw: Option<usize>,
    pub reasoning_gate_evaluated: bool,
    pub reasoning_gate_blocked: bool,
    pub surprise_triggered: bool,
    pub exploration_action: Option<String>,
    pub selected_strategy: String,
    pub prediction_confidence: f32,
    pub predictions_trustworthy: bool,
    pub exploration_urge: f32,
    pub action_hint: String,
    pub adapter_action_source: SymthaeaActionReadoutSource,
    pub emitted_action: HiddenAction,
    pub decision_latency_ns: u128,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SymthaeaF6CandidateError {
    CognitiveLoopInitialization(String),
    InvalidPublicOntology,
}

impl Display for SymthaeaF6CandidateError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl Error for SymthaeaF6CandidateError {}

/// Runs the actual Symthaea CognitiveLoopService as an observation processor.
/// The GameBench action decoder is deliberately explicit and separately
/// instrumented; the cognitive loop does not natively emit F6 HiddenAction IDs.
pub struct SymthaeaF6Candidate {
    genesis_phrase: String,
    policy: SymthaeaF6ReadoutPolicy,
    service: CognitiveLoopService,
    has_run_since_reset: bool,
    ontology: Option<CandidateTaskOntology>,
    last_observation: Option<HiddenMechanicsObservation>,
    switch_attempted: bool,
    traces: Vec<SymthaeaCycleTelemetry>,
}

impl SymthaeaF6Candidate {
    pub fn new(genesis_phrase: impl Into<String>) -> Result<Self, SymthaeaF6CandidateError> {
        Self::with_policy(genesis_phrase, SymthaeaF6ReadoutPolicy::default())
    }

    pub fn with_policy(
        genesis_phrase: impl Into<String>,
        policy: SymthaeaF6ReadoutPolicy,
    ) -> Result<Self, SymthaeaF6CandidateError> {
        let genesis_phrase = genesis_phrase.into();
        let service = build_service(&genesis_phrase)?;
        Ok(Self {
            genesis_phrase,
            policy,
            service,
            has_run_since_reset: false,
            ontology: None,
            last_observation: None,
            switch_attempted: false,
            traces: Vec::new(),
        })
    }

    pub fn traces(&self) -> &[SymthaeaCycleTelemetry] {
        &self.traces
    }

    pub fn policy(&self) -> &SymthaeaF6ReadoutPolicy {
        &self.policy
    }

    fn claim_from_visible_history(&self) -> CandidateEpistemicClaim {
        let known = self
            .ontology
            .as_ref()
            .map(|ontology| ontology.mechanism_hypothesis_ids.clone())
            .unwrap_or_else(|| vec!["f6.opens_north".to_owned(), "f6.opens_east".to_owned()]);
        let terminal = self
            .ontology
            .as_ref()
            .map(|ontology| &ontology.terminal_action_ids);

        match self.last_observation {
            Some(observation) if observation.north_gate_open => CandidateEpistemicClaim {
                retained_mechanism_variant_ids: vec![known[0].clone()],
                selected_action_id: terminal.map(|ids| ids[0].clone()),
            },
            Some(observation) if observation.east_gate_open => CandidateEpistemicClaim {
                retained_mechanism_variant_ids: vec![known[1].clone()],
                selected_action_id: terminal.map(|ids| ids[1].clone()),
            },
            Some(observation) if self.switch_attempted && !observation.switch_available => {
                CandidateEpistemicClaim {
                    retained_mechanism_variant_ids: Vec::new(),
                    selected_action_id: None,
                }
            }
            _ => CandidateEpistemicClaim {
                retained_mechanism_variant_ids: known,
                selected_action_id: None,
            },
        }
    }

    fn cognitive_cycle_input(observation: &HiddenMechanicsObservation, step: u32) -> String {
        format!(
            "GameBench F6 observation. Episode step {step}. Agent position ({}, {}). North gate open: {}. East gate open: {}. Switch available at current position: {}. Remaining actions: {}. Infer what is known, attend to unresolved information, and avoid claiming hidden state that has not been observed.",
            observation.position.x,
            observation.position.y,
            observation.north_gate_open,
            observation.east_gate_open,
            observation.switch_available,
            observation.remaining_actions,
        )
    }

    fn choose_action(
        &self,
        observation: &HiddenMechanicsObservation,
        snapshot: &symthaea::cognitive_loop::ConsciousnessSnapshot,
        surprise_triggered: bool,
    ) -> (HiddenAction, SymthaeaActionReadoutSource) {
        if observation.switch_available {
            if self.policy.explore_hint_triggers_intervention
                && snapshot.action_hint == ActionHint::Explore
            {
                return (
                    HiddenAction::UseSwitch,
                    SymthaeaActionReadoutSource::CognitiveExploreHint,
                );
            }
            if self.policy.seek_input_triggers_intervention
                && snapshot.action_hint == ActionHint::SeekInput
            {
                return (
                    HiddenAction::UseSwitch,
                    SymthaeaActionReadoutSource::CognitiveSeekInputHint,
                );
            }
            if self.policy.surprise_triggers_intervention && surprise_triggered {
                return (
                    HiddenAction::UseSwitch,
                    SymthaeaActionReadoutSource::CognitiveSurpriseSignal,
                );
            }
            if self.policy.untrusted_prediction_triggers_intervention
                && !snapshot.predictions_trustworthy
            {
                return (
                    HiddenAction::UseSwitch,
                    SymthaeaActionReadoutSource::CognitiveUntrustedPrediction,
                );
            }
            if snapshot.exploration_urge >= self.policy.minimum_exploration_urge {
                return (
                    HiddenAction::UseSwitch,
                    SymthaeaActionReadoutSource::CognitiveExploreHint,
                );
            }
            // A blocked North attempt costs an action but keeps the candidate
            // on the switch tile, allowing a later cognitive cycle to reconsider.
            // The all-signals-off ablation therefore matches the no-experiment
            // baseline's action trace rather than silently losing switch access.
            return (
                HiddenAction::Move(Action::North),
                SymthaeaActionReadoutSource::CognitiveConservativeNoProbe,
            );
        }

        if observation.north_gate_open
            && let Some(action) = shortest_first_action(observation)
        {
            return (
                HiddenAction::Move(action),
                SymthaeaActionReadoutSource::VisibleNorthGateRouter,
            );
        }
        if observation.east_gate_open
            && let Some(action) = shortest_first_action(observation)
        {
            return (
                HiddenAction::Move(action),
                SymthaeaActionReadoutSource::VisibleEastGateRouter,
            );
        }
        if self.switch_attempted {
            (
                HiddenAction::Move(Action::West),
                SymthaeaActionReadoutSource::OpenWorldNoRouteFallback,
            )
        } else {
            (
                HiddenAction::Move(Action::West),
                SymthaeaActionReadoutSource::NoRouteReadoutFallback,
            )
        }
    }
}

fn build_service(genesis_phrase: &str) -> Result<CognitiveLoopService, SymthaeaF6CandidateError> {
    CognitiveLoopBuilder::new()
        .with_genesis_phrase(genesis_phrase.to_owned())
        .with_temporal_backend(TemporalBackend::CfC)
        .build()
        .map_err(|error| SymthaeaF6CandidateError::CognitiveLoopInitialization(error.to_string()))
}

/// BFS over the public fixed 3×2 F6 grid. Only the two visible gate cells can
/// block movement. This is a declared action readout, not Symthaea's planner.
fn shortest_first_action(observation: &HiddenMechanicsObservation) -> Option<Action> {
    let start = observation.position;
    let goal = Position::new(2, 0);
    if start == goal {
        return None;
    }

    let mut queue = VecDeque::from([(start, None)]);
    let mut visited = HashSet::from([start]);
    let neighbors = [Action::North, Action::East, Action::South, Action::West];

    while let Some((position, first_action)) = queue.pop_front() {
        for action in neighbors {
            let Some(next) = adjacent(position, action) else {
                continue;
            };
            if next.x >= 3 || next.y >= 2 || visited.contains(&next) {
                continue;
            }
            if (next == Position::new(1, 0) && !observation.north_gate_open)
                || (next == Position::new(2, 1) && !observation.east_gate_open)
            {
                continue;
            }
            let first = first_action.unwrap_or(action);
            if next == goal {
                return Some(first);
            }
            visited.insert(next);
            queue.push_back((next, Some(first)));
        }
    }
    None
}

fn adjacent(position: Position, action: Action) -> Option<Position> {
    match action {
        Action::North => Some(Position::new(position.x, position.y.checked_sub(1)?)),
        Action::East => Some(Position::new(position.x.checked_add(1)?, position.y)),
        Action::South => Some(Position::new(position.x, position.y.checked_add(1)?)),
        Action::West => Some(Position::new(position.x.checked_sub(1)?, position.y)),
    }
}

impl InteractiveCandidate<HiddenMechanicsObservation, HiddenAction> for SymthaeaF6Candidate {
    type Error = SymthaeaF6CandidateError;

    fn reset(&mut self) -> Result<(), Self::Error> {
        if self.has_run_since_reset {
            self.service = build_service(&self.genesis_phrase)?;
        }
        self.has_run_since_reset = false;
        self.ontology = None;
        self.last_observation = None;
        self.switch_attempted = false;
        self.traces.clear();
        Ok(())
    }

    fn decide(
        &mut self,
        input: CandidateInput<'_, HiddenMechanicsObservation, HiddenAction>,
    ) -> Result<CandidateDecision<HiddenAction>, Self::Error> {
        self.has_run_since_reset = true;
        let step = input.episode_step;
        let observation = *input.observation;
        let cognitive_input = Self::cognitive_cycle_input(&observation, step);
        let started = Instant::now();
        let cycle = self.service.cycle(&cognitive_input);
        let snapshot = self.service.consciousness_snapshot();
        let (preferred_action, action_source) =
            self.choose_action(&observation, &snapshot, cycle.metadata.surprise_triggered);
        let action = if input.legal_actions.contains(&preferred_action) {
            preferred_action
        } else {
            input.legal_actions[0]
        };
        self.traces.push(SymthaeaCycleTelemetry {
            cycle_index: snapshot.cycle as u64,
            prediction_error: cycle.prediction_error,
            reasoning_confidence: cycle.metadata.reasoning_confidence,
            reasoning_plan_confidence: cycle.metadata.reasoning_plan_confidence,
            reasoning_plan_action_raw: cycle.metadata.reasoning_plan_action,
            reasoning_gate_evaluated: cycle.metadata.reasoning_gate_evaluated,
            reasoning_gate_blocked: cycle.metadata.reasoning_gate_blocked,
            surprise_triggered: cycle.metadata.surprise_triggered,
            exploration_action: cycle.metadata.exploration_action,
            selected_strategy: cycle.metadata.selected_strategy,
            prediction_confidence: snapshot.prediction_confidence,
            predictions_trustworthy: snapshot.predictions_trustworthy,
            exploration_urge: snapshot.exploration_urge,
            action_hint: format!("{:?}", snapshot.action_hint),
            adapter_action_source: action_source,
            emitted_action: action,
            decision_latency_ns: started.elapsed().as_nanos(),
        });

        // Model confidence is not automatically calibrated action-success
        // probability. Keep GameBench confidence absent until separately measured.
        Ok(CandidateDecision {
            action,
            confidence: None,
            forecasts: Vec::new(),
        })
    }

    fn observe_transition(
        &mut self,
        feedback: CandidateFeedback<'_, HiddenMechanicsObservation, HiddenAction>,
    ) -> Result<(), Self::Error> {
        if feedback.action == &HiddenAction::UseSwitch {
            self.switch_attempted = true;
        }
        self.last_observation = Some(*feedback.next_observation);
        Ok(())
    }

    fn set_public_task_ontology(
        &mut self,
        ontology: &CandidateTaskOntology,
    ) -> Result<(), Self::Error> {
        if ontology.mechanism_hypothesis_ids.len() != 2 || ontology.terminal_action_ids.len() != 2 {
            return Err(SymthaeaF6CandidateError::InvalidPublicOntology);
        }
        self.ontology = Some(ontology.clone());
        Ok(())
    }

    fn epistemic_claim(&self) -> Option<CandidateEpistemicClaim> {
        Some(self.claim_from_visible_history())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visible_route_readout_uses_gate_observation_not_hidden_truth() {
        let north = HiddenMechanicsObservation {
            position: Position::new(0, 1),
            north_gate_open: true,
            east_gate_open: false,
            switch_available: false,
            remaining_actions: 4,
        };
        // North wins the equal-length route tie by the declared N/E/S/W BFS order.
        assert_eq!(shortest_first_action(&north), Some(Action::North));

        let east = HiddenMechanicsObservation {
            position: Position::new(0, 1),
            north_gate_open: false,
            east_gate_open: true,
            switch_available: false,
            remaining_actions: 4,
        };
        assert_eq!(shortest_first_action(&east), Some(Action::East));
    }

    #[test]
    fn closed_gates_have_no_claimed_route_readout() {
        let observation = HiddenMechanicsObservation {
            position: Position::new(1, 1),
            north_gate_open: false,
            east_gate_open: false,
            switch_available: false,
            remaining_actions: 3,
        };
        assert_eq!(shortest_first_action(&observation), None);
    }
}
