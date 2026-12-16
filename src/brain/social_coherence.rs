// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
//! # Social Coherence: Theory of Mind and Social Reasoning
//!
//! Implements social cognition capabilities including:
//! - Theory of Mind (ToM) - modeling others' mental states
//! - Social relationship tracking
//! - Cooperative reasoning
//! - Trust and reputation modeling

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use symthaea_core::hdc::ContinuousHV;

#[cfg(test)]
use super::social_calibration::CalibrationDisposition;
use super::social_calibration::{
    CalibrationAssessment, CalibrationError, CalibrationPolicy, CalibrationSummary,
    SocialPredictionCalibration,
};

/// Configuration for social coherence
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SocialCoherenceConfig {
    /// Embedding dimension
    pub dimension: usize,
    /// Maximum agents to model
    pub max_agents: usize,
    /// Trust decay rate per interaction
    pub trust_decay: f32,
    /// Minimum trust threshold for cooperation
    pub cooperation_threshold: f32,
    /// Memory for past interactions
    pub interaction_memory: usize,
}

impl Default for SocialCoherenceConfig {
    fn default() -> Self {
        Self {
            dimension: 512,
            max_agents: 100,
            trust_decay: 0.01,
            cooperation_threshold: 0.3,
            interaction_memory: 50,
        }
    }
}

/// Mental state model of another agent
#[derive(Debug, Clone)]
pub struct MentalModel {
    /// Agent identifier
    pub agent_id: String,
    /// Estimated beliefs (as embedding)
    pub beliefs: ContinuousHV,
    /// Estimated desires/goals
    pub desires: ContinuousHV,
    /// Estimated intentions
    pub intentions: ContinuousHV,
    /// Estimated emotional state
    pub emotional_state: EmotionalState,
    /// Heuristic familiarity/representation confidence; NOT a calibrated probability.
    /// Use SocialPredictionCalibration for outcome-verified forecast calibration.
    pub confidence: f32,
    /// Last update timestamp
    pub last_updated: u64,
    /// Number of observations
    pub observation_count: u64,
}

/// Simplified emotional state for modeling others
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct EmotionalState {
    /// Positive/negative valence (-1 to 1)
    pub valence: f32,
    /// Low/high arousal (0 to 1)
    pub arousal: f32,
    /// Trust level toward self (0 to 1)
    pub trust_toward_us: f32,
}

impl Default for EmotionalState {
    fn default() -> Self {
        Self {
            valence: 0.0,
            arousal: 0.5,
            trust_toward_us: 0.5,
        }
    }
}

/// A social relationship between agents
#[derive(Debug, Clone)]
pub struct Relationship {
    /// Agent we have relationship with
    pub agent_id: String,
    /// Relationship type
    pub relationship_type: RelationshipType,
    /// Trust level (0 to 1)
    pub trust: f32,
    /// Familiarity level (0 to 1)
    pub familiarity: f32,
    /// Reciprocity balance (-1 to 1)
    pub reciprocity: f32,
    /// History of interactions
    pub interaction_history: VecDeque<Interaction>,
    /// Total positive interactions
    pub positive_interactions: u64,
    /// Total negative interactions
    pub negative_interactions: u64,
}

/// Type of social relationship
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RelationshipType {
    /// Unknown/new agent
    Unknown,
    /// Acquaintance
    Acquaintance,
    /// Cooperative partner
    Ally,
    /// Competitive relationship
    Rival,
    /// Trusted collaborator
    Friend,
    /// Authoritative relationship
    Authority,
    /// Subordinate relationship
    Subordinate,
}

/// Record of a social interaction
#[derive(Debug, Clone)]
pub struct Interaction {
    /// Interaction timestamp
    pub timestamp: u64,
    /// Type of interaction
    pub interaction_type: InteractionType,
    /// Outcome valence (-1 to 1)
    pub outcome: f32,
    /// Context embedding
    pub context: ContinuousHV,
    /// Our action
    pub our_action: String,
    /// Their response
    pub their_response: String,
}

/// Type of social interaction
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum InteractionType {
    /// Cooperative exchange
    Cooperation,
    /// Competitive interaction
    Competition,
    /// Information sharing
    Communication,
    /// Negotiation
    Negotiation,
    /// Conflict
    Conflict,
    /// Help given/received
    Help,
    /// Resource exchange
    Exchange,
}

/// Result of social reasoning
#[derive(Debug, Clone)]
pub struct SocialReasoningResult {
    /// Recommended action
    pub recommended_action: String,
    /// Predicted response from other agent
    pub predicted_response: String,
    /// Legacy heuristic confidence; NOT a calibrated probability or authorization.
    pub confidence: f32,
    /// Risk assessment
    pub risk: f32,
    /// Potential reward
    pub potential_reward: f32,
    /// Reasoning explanation
    pub reasoning: Vec<String>,
}

/// The social coherence system
#[derive(Debug)]
pub struct SocialCoherence {
    /// Configuration
    config: SocialCoherenceConfig,
    /// Mental models of other agents
    mental_models: HashMap<String, MentalModel>,
    /// Relationships with other agents
    relationships: HashMap<String, Relationship>,
    /// Self-model for comparison
    self_model: MentalModel,
    /// Current timestamp
    timestamp: u64,
    /// Statistics
    stats: SocialCoherenceStats,
    /// Domain-scoped calibration from forecast outcomes; separate from relationship trust.
    prediction_calibration: SocialPredictionCalibration,
}

/// Statistics for social coherence
#[derive(Debug, Clone, Default)]
pub struct SocialCoherenceStats {
    /// Total agents modeled
    pub agents_modeled: u64,
    /// Total interactions recorded
    pub interactions_recorded: u64,
    /// Successful predictions
    pub successful_predictions: u64,
    /// Total predictions made
    pub total_predictions: u64,
    /// Average trust level
    pub avg_trust: f32,
    /// Cooperation rate
    pub cooperation_rate: f32,
}

impl SocialCoherence {
    /// Create a new social coherence system
    pub fn new(config: SocialCoherenceConfig) -> Self {
        let dim = config.dimension;

        // Initialize self-model with deterministic seeds
        let self_model = MentalModel {
            agent_id: "self".to_string(),
            beliefs: ContinuousHV::random(dim, 0x5E1F_BE1F), // "SELF_BEL"
            desires: ContinuousHV::random(dim, 0x5E1F_DE51), // "SELF_DES"
            intentions: ContinuousHV::random(dim, 0x5E1F_1714), // "SELF_INT"
            emotional_state: EmotionalState::default(),
            confidence: 1.0,
            last_updated: 0,
            observation_count: 0,
        };

        Self {
            config,
            mental_models: HashMap::new(),
            relationships: HashMap::new(),
            self_model,
            timestamp: 0,
            stats: SocialCoherenceStats::default(),
            prediction_calibration: SocialPredictionCalibration::default(),
        }
    }

    /// Create a social coherence system with an explicit calibration policy.
    ///
    /// The policy bounds directed forecast scopes and retained evaluation units.
    /// Calibration remains separate from relationship trust and authorization.
    pub fn with_calibration_policy(
        config: SocialCoherenceConfig,
        policy: CalibrationPolicy,
    ) -> Result<Self, CalibrationError> {
        let mut social_coherence = Self::new(config);
        social_coherence.prediction_calibration = SocialPredictionCalibration::new(policy)?;
        Ok(social_coherence)
    }

    /// Observe an agent and update mental model
    pub fn observe_agent(
        &mut self,
        agent_id: &str,
        observed_behavior: &ContinuousHV,
        context: &ContinuousHV,
    ) {
        self.timestamp += 1;

        // Hash agent_id for deterministic seeds
        let mut seed: u64 = 0x0B5E_BEE7; // "OBSERVE"
        for byte in agent_id.bytes() {
            seed = seed.wrapping_mul(31).wrapping_add(byte as u64);
        }
        let dim = self.config.dimension;
        let ts = self.timestamp;
        let model = self
            .mental_models
            .entry(agent_id.to_string())
            .or_insert_with(|| MentalModel {
                agent_id: agent_id.to_string(),
                beliefs: ContinuousHV::random(dim, seed),
                desires: ContinuousHV::random(dim, seed.wrapping_add(1)),
                intentions: ContinuousHV::random(dim, seed.wrapping_add(2)),
                emotional_state: EmotionalState::default(),
                confidence: 0.1,
                last_updated: ts,
                observation_count: 0,
            });

        // Update model based on observation
        model.intentions = ContinuousHV::bundle_owned(&[
            model.intentions.clone(),
            observed_behavior.clone().scale(0.3),
        ]);
        model.beliefs =
            ContinuousHV::bundle_owned(&[model.beliefs.clone(), context.clone().scale(0.1)]);
        model.observation_count += 1;
        model.last_updated = self.timestamp;

        // Increase confidence with more observations
        model.confidence = (model.confidence + 0.05).min(0.95);

        // Update stats after model borrow is done
        self.stats.agents_modeled = self.mental_models.len() as u64;
    }

    /// Record an interaction with an agent
    pub fn record_interaction(
        &mut self,
        agent_id: &str,
        interaction_type: InteractionType,
        outcome: f32,
        context: ContinuousHV,
        our_action: impl Into<String>,
        their_response: impl Into<String>,
    ) {
        self.timestamp += 1;
        self.stats.interactions_recorded += 1;

        let relationship = self
            .relationships
            .entry(agent_id.to_string())
            .or_insert_with(|| Relationship {
                agent_id: agent_id.to_string(),
                relationship_type: RelationshipType::Unknown,
                trust: 0.5,
                familiarity: 0.0,
                reciprocity: 0.0,
                interaction_history: VecDeque::new(),
                positive_interactions: 0,
                negative_interactions: 0,
            });

        // Record interaction
        let interaction = Interaction {
            timestamp: self.timestamp,
            interaction_type,
            outcome,
            context,
            our_action: our_action.into(),
            their_response: their_response.into(),
        };

        relationship.interaction_history.push_back(interaction);
        if relationship.interaction_history.len() > self.config.interaction_memory {
            relationship.interaction_history.pop_front();
        }

        // Update trust based on outcome
        if outcome > 0.0 {
            relationship.positive_interactions += 1;
            relationship.trust = (relationship.trust + outcome * 0.1).min(1.0);
        } else {
            relationship.negative_interactions += 1;
            relationship.trust = (relationship.trust + outcome * 0.1).max(0.0);
        }

        // Update familiarity
        relationship.familiarity = (relationship.familiarity + 0.05).min(1.0);

        // Update reciprocity
        if interaction_type == InteractionType::Cooperation
            || interaction_type == InteractionType::Help
        {
            relationship.reciprocity = (relationship.reciprocity + 0.1).min(1.0);
        }

        // Save trust value before releasing borrow (NLL ends borrow here automatically)
        let current_trust = relationship.trust;

        // Classify relationship type (needs &mut self)
        self.classify_relationship(agent_id);

        // Update agent's emotional model
        if let Some(model) = self.mental_models.get_mut(agent_id) {
            model.emotional_state.trust_toward_us = current_trust;
            if outcome > 0.0 {
                model.emotional_state.valence = (model.emotional_state.valence + 0.1).min(1.0);
            } else {
                model.emotional_state.valence = (model.emotional_state.valence - 0.1).max(-1.0);
            }
        }

        // Update average trust
        let total_trust: f32 = self.relationships.values().map(|r| r.trust).sum();
        self.stats.avg_trust = total_trust / self.relationships.len().max(1) as f32;
    }

    /// Classify relationship type based on history
    fn classify_relationship(&mut self, agent_id: &str) {
        if let Some(rel) = self.relationships.get_mut(agent_id) {
            let total = (rel.positive_interactions + rel.negative_interactions) as f32;
            if total < 3.0 {
                rel.relationship_type = RelationshipType::Unknown;
            } else {
                let positive_ratio = rel.positive_interactions as f32 / total;
                rel.relationship_type = if positive_ratio > 0.8 && rel.trust > 0.7 {
                    RelationshipType::Friend
                } else if positive_ratio > 0.6 {
                    RelationshipType::Ally
                } else if positive_ratio > 0.4 {
                    RelationshipType::Acquaintance
                } else {
                    RelationshipType::Rival
                };
            }
        }
    }

    /// Predict how an agent will respond to an action
    pub fn predict_response(
        &self,
        agent_id: &str,
        proposed_action: &ContinuousHV,
    ) -> Option<SocialReasoningResult> {
        let model = self.mental_models.get(agent_id)?;
        let relationship = self.relationships.get(agent_id);

        let trust = relationship.map(|r| r.trust).unwrap_or(0.5);

        // Estimate alignment between action and agent's intentions
        let alignment = proposed_action.similarity(&model.intentions);

        // Calculate predicted response characteristics
        let predicted_valence = if alignment > 0.5 {
            "positive"
        } else if alignment < -0.5 {
            "negative"
        } else {
            "neutral"
        };

        let confidence = model.confidence * (0.5 + trust * 0.5);

        let mut reasoning = Vec::new();
        reasoning.push(format!(
            "Agent {} has {} confidence model",
            agent_id, model.confidence
        ));
        reasoning.push(format!("Action-intention alignment: {alignment:.2}"));
        reasoning.push(format!("Trust level: {trust:.2}"));

        let risk = if alignment < 0.0 {
            (-alignment * 0.5).min(1.0)
        } else {
            0.1
        };
        let potential_reward = if alignment > 0.0 {
            alignment * trust
        } else {
            0.0
        };

        Some(SocialReasoningResult {
            recommended_action: format!(
                "Proceed with {} caution",
                if risk > 0.5 { "high" } else { "low" }
            ),
            predicted_response: format!("{predicted_valence} response expected"),
            confidence,
            risk,
            potential_reward,
            reasoning,
        })
    }

    /// Legacy relationship heuristic for compatibility only.
    ///
    /// This is NOT a permission, identity, safety, or calibrated-reliability check.
    /// Unknown peers retain the historical true result; high-impact callers need
    /// explicit typed policy and authorization checks instead.
    pub fn should_cooperate(&self, agent_id: &str) -> bool {
        if let Some(relationship) = self.relationships.get(agent_id) {
            relationship.trust >= self.config.cooperation_threshold
        } else {
            // Default to cautious cooperation with unknown agents
            true
        }
    }

    /// Issue a directed social forecast before its outcome is observed.
    ///
    /// The caller must supply a genuine event probability from a forecasting
    /// model. Do not derive this from MentalModel.confidence, relationship trust,
    /// or the heuristic confidence returned by predict_response().
    pub fn issue_social_forecast(
        &mut self,
        forecaster_id: &str,
        target_id: &str,
        scope: &str,
        evaluation_unit_id: &str,
        forecast_probability: f64,
    ) -> Result<(), CalibrationError> {
        self.prediction_calibration.issue_forecast(
            forecaster_id,
            target_id,
            scope,
            evaluation_unit_id,
            forecast_probability,
        )
    }

    /// Resolve one previously issued forecast against a unique outcome-evidence reference.
    ///
    /// The caller is responsible for authenticating and independently verifying
    /// the referenced outcome evidence. A reference is required and cannot be
    /// reused within the same directed forecaster-target-scope ledger.
    pub fn resolve_social_forecast(
        &mut self,
        forecaster_id: &str,
        target_id: &str,
        scope: &str,
        evaluation_unit_id: &str,
        occurred: bool,
        outcome_evidence_ref: &str,
    ) -> Result<(), CalibrationError> {
        self.prediction_calibration.resolve_forecast(
            forecaster_id,
            target_id,
            scope,
            evaluation_unit_id,
            occurred,
            outcome_evidence_ref,
        )
    }

    /// Return the evidence reference for one resolved social forecast.
    #[must_use]
    pub fn social_forecast_evidence_ref(
        &self,
        forecaster_id: &str,
        target_id: &str,
        scope: &str,
        evaluation_unit_id: &str,
    ) -> Option<&str> {
        self.prediction_calibration.resolution_evidence_ref(
            forecaster_id,
            target_id,
            scope,
            evaluation_unit_id,
        )
    }

    /// Import a forecast and resolved outcome atomically from a validated archive.
    ///
    /// New live runtime callers should use issue_social_forecast followed by
    /// resolve_social_forecast so ordering and outcome-evidence references are retained.
    pub fn record_social_forecast_outcome(
        &mut self,
        forecaster_id: &str,
        target_id: &str,
        scope: &str,
        evaluation_unit_id: &str,
        forecast_probability: f64,
        occurred: bool,
    ) -> Result<(), CalibrationError> {
        self.prediction_calibration.record_outcome(
            forecaster_id,
            target_id,
            scope,
            evaluation_unit_id,
            forecast_probability,
            occurred,
        )
    }

    /// Get recent calibration for one directed forecaster-target pair and scope.
    pub fn social_forecast_calibration(
        &self,
        forecaster_id: &str,
        target_id: &str,
        scope: &str,
    ) -> Option<CalibrationSummary> {
        self.prediction_calibration
            .summary(forecaster_id, target_id, scope)
    }

    /// Assess forecast quality without converting it into trust or permission.
    #[must_use]
    pub fn social_forecast_assessment(
        &self,
        forecaster_id: &str,
        target_id: &str,
        scope: &str,
    ) -> CalibrationAssessment {
        self.prediction_calibration
            .assess(forecaster_id, target_id, scope)
    }

    /// Get mental model for an agent
    pub fn get_mental_model(&self, agent_id: &str) -> Option<&MentalModel> {
        self.mental_models.get(agent_id)
    }

    /// Get relationship with an agent
    pub fn get_relationship(&self, agent_id: &str) -> Option<&Relationship> {
        self.relationships.get(agent_id)
    }

    /// Get all allies (trusted cooperative agents)
    pub fn get_allies(&self) -> Vec<&Relationship> {
        self.relationships
            .values()
            .filter(|r| {
                matches!(
                    r.relationship_type,
                    RelationshipType::Ally | RelationshipType::Friend
                )
            })
            .collect()
    }

    /// Get all rivals
    pub fn get_rivals(&self) -> Vec<&Relationship> {
        self.relationships
            .values()
            .filter(|r| r.relationship_type == RelationshipType::Rival)
            .collect()
    }

    /// Get self model
    pub fn self_model(&self) -> &MentalModel {
        &self.self_model
    }

    /// Update self model
    pub fn update_self_model(
        &mut self,
        beliefs: ContinuousHV,
        desires: ContinuousHV,
        intentions: ContinuousHV,
    ) {
        self.self_model.beliefs = beliefs;
        self.self_model.desires = desires;
        self.self_model.intentions = intentions;
        self.self_model.last_updated = self.timestamp;
    }

    /// Remove an agent's mental model and relationship.
    ///
    /// Returns `true` if the agent was present (model or relationship removed).
    pub fn remove_agent(&mut self, agent_id: &str) -> bool {
        let model_removed = self.mental_models.remove(agent_id).is_some();
        let rel_removed = self.relationships.remove(agent_id).is_some();
        if model_removed || rel_removed {
            self.stats.agents_modeled = self.mental_models.len() as u64;
        }
        model_removed || rel_removed
    }

    /// Get statistics
    pub fn stats(&self) -> &SocialCoherenceStats {
        &self.stats
    }

    /// Decay trust for all relationships over time
    pub fn decay_trust(&mut self) {
        for relationship in self.relationships.values_mut() {
            // Decay toward neutral (0.5)
            let decay = self.config.trust_decay;
            if relationship.trust > 0.5 {
                relationship.trust = (relationship.trust - decay).max(0.5);
            } else if relationship.trust < 0.5 {
                relationship.trust = (relationship.trust + decay).min(0.5);
            }
        }
    }
}

impl Default for SocialCoherence {
    fn default() -> Self {
        Self::new(SocialCoherenceConfig::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_social_coherence_creation() {
        let sc = SocialCoherence::default();
        assert_eq!(sc.mental_models.len(), 0);
        assert_eq!(sc.relationships.len(), 0);
    }

    #[test]
    fn test_agent_observation() {
        let mut sc = SocialCoherence::default();

        let behavior = ContinuousHV::random(512, 0xBEEF_0001);
        let context = ContinuousHV::random(512, 0xBEEF_0002);

        sc.observe_agent("agent1", &behavior, &context);

        assert!(sc.get_mental_model("agent1").is_some());
    }

    #[test]
    fn test_interaction_recording() {
        let mut sc = SocialCoherence::default();

        sc.record_interaction(
            "agent1",
            InteractionType::Cooperation,
            0.8,
            ContinuousHV::random(512, 0xBEEF_0003),
            "helped",
            "thanked",
        );

        let rel = sc.get_relationship("agent1").unwrap();
        assert!(rel.trust > 0.5);
        assert_eq!(rel.positive_interactions, 1);
    }

    #[test]
    fn test_cooperation_decision() {
        let mut sc = SocialCoherence::default();

        // Build trust through positive interactions
        for i in 0..5 {
            sc.record_interaction(
                "trusted_agent",
                InteractionType::Cooperation,
                0.9,
                ContinuousHV::random(512, 0xBEEF_0004 + i as u64),
                "cooperated",
                "cooperated back",
            );
        }

        assert!(sc.should_cooperate("trusted_agent"));

        // Build distrust through negative interactions
        for i in 0..10 {
            sc.record_interaction(
                "untrusted_agent",
                InteractionType::Conflict,
                -0.8,
                ContinuousHV::random(512, 0xBEEF_0010 + i as u64),
                "offered",
                "betrayed",
            );
        }

        assert!(!sc.should_cooperate("untrusted_agent"));
    }

    #[test]
    fn test_relationship_classification() {
        let mut sc = SocialCoherence::default();

        // Many positive interactions should create ally/friend
        for i in 0..10 {
            sc.record_interaction(
                "friend",
                InteractionType::Help,
                0.9,
                ContinuousHV::random(512, 0xBEEF_0020 + i as u64),
                "helped",
                "helped back",
            );
        }

        let rel = sc.get_relationship("friend").unwrap();
        assert!(matches!(
            rel.relationship_type,
            RelationshipType::Friend | RelationshipType::Ally
        ));
    }

    #[test]
    fn test_trust_decay_toward_neutral() {
        let mut sc = SocialCoherence::default();

        // Build high trust
        for i in 0..5 {
            sc.record_interaction(
                "agent_high",
                InteractionType::Help,
                0.9,
                ContinuousHV::random(512, 0xDECA_0001 + i as u64),
                "helped",
                "thanked",
            );
        }
        // Build low trust
        for i in 0..5 {
            sc.record_interaction(
                "agent_low",
                InteractionType::Conflict,
                -0.8,
                ContinuousHV::random(512, 0xDECA_0010 + i as u64),
                "competed",
                "attacked",
            );
        }

        let high_before = sc.get_relationship("agent_high").unwrap().trust;
        let low_before = sc.get_relationship("agent_low").unwrap().trust;

        // Decay multiple times
        for _ in 0..20 {
            sc.decay_trust();
        }

        let high_after = sc.get_relationship("agent_high").unwrap().trust;
        let low_after = sc.get_relationship("agent_low").unwrap().trust;

        // High trust should decay toward 0.5
        assert!(high_after < high_before, "High trust should decay");
        assert!(high_after >= 0.5, "Trust should not decay below 0.5");

        // Low trust should increase toward 0.5
        assert!(low_after > low_before, "Low trust should increase");
        assert!(low_after <= 0.5, "Trust should not exceed 0.5");
    }

    #[test]
    fn test_mental_model_confidence_growth() {
        let mut sc = SocialCoherence::default();

        for i in 0..10 {
            let behavior = ContinuousHV::random(512, 0xC0DE_0001 + i as u64);
            let context = ContinuousHV::random(512, 0xC0DE_0010 + i as u64);
            sc.observe_agent("observed", &behavior, &context);
        }

        let model = sc.get_mental_model("observed").unwrap();
        assert_eq!(model.observation_count, 10);
        // Confidence should have grown: starts at 0.1, +0.05 per observation, capped at 0.95
        let expected = (0.1 + 0.05 * 10.0_f32).min(0.95);
        assert!(
            (model.confidence - expected).abs() < 0.001,
            "Confidence should be ~{expected}: got {}",
            model.confidence
        );
    }

    #[test]
    fn test_predict_response_unknown_agent() {
        let sc = SocialCoherence::default();
        let action = ContinuousHV::random(512, 0xFEED_0001);

        // Unknown agent should return None
        assert!(sc.predict_response("nonexistent", &action).is_none());
    }

    #[test]
    fn calibration_policy_is_configurable_without_changing_social_defaults() {
        let policy = CalibrationPolicy {
            max_scopes: 1,
            ..CalibrationPolicy::default()
        };
        let mut sc =
            SocialCoherence::with_calibration_policy(SocialCoherenceConfig::default(), policy)
                .unwrap();

        sc.record_social_forecast_outcome(
            "self",
            "peer-a",
            "navigation/v1",
            "decision-1",
            0.9,
            true,
        )
        .unwrap();
        assert_eq!(
            sc.record_social_forecast_outcome(
                "self",
                "peer-b",
                "navigation/v1",
                "decision-2",
                0.9,
                true,
            ),
            Err(CalibrationError::ScopeCapacityExceeded)
        );
    }

    #[test]
    fn social_forecast_lifecycle_records_only_evidence_backed_resolutions() {
        let mut sc = SocialCoherence::default();
        sc.issue_social_forecast(
            "self",
            "peer",
            "negotiation/v1",
            "round-7",
            0.8,
        )
        .unwrap();

        assert!(
            sc.social_forecast_calibration("self", "peer", "negotiation/v1")
                .is_none()
        );

        assert_eq!(
            sc.resolve_social_forecast(
                "self",
                "peer",
                "negotiation/v1",
                "round-7",
                true,
                "",
            ),
            Err(CalibrationError::EmptyOutcomeEvidenceRef)
        );
        sc.resolve_social_forecast(
            "self",
            "peer",
            "negotiation/v1",
            "round-7",
            true,
            "sha256:outcome-round-7",
        )
        .unwrap();

        let summary = sc
            .social_forecast_calibration("self", "peer", "negotiation/v1")
            .unwrap();
        assert_eq!(summary.observations, 1);
        assert_eq!(
            sc.social_forecast_evidence_ref(
                "self",
                "peer",
                "negotiation/v1",
                "round-7",
            ),
            Some("sha256:outcome-round-7")
        );
        assert!(sc.get_relationship("peer").is_none());
    }

    #[test]
    fn directed_forecast_calibration_is_separate_from_relationship_trust() {
        let mut sc = SocialCoherence::default();
        assert!(sc.get_relationship("peer").is_none());

        for index in 0..30 {
            sc.record_social_forecast_outcome(
                "self",
                "peer",
                "navigation/v1",
                &format!("decision-{index}"),
                0.9,
                index < 27,
            )
            .unwrap();
        }

        let assessment = sc.social_forecast_assessment("self", "peer", "navigation/v1");
        assert!(assessment.meets_policy());
        assert!(sc.get_relationship("peer").is_none());
        // Preserve the legacy API's historical behavior; it is not authorization.
        assert!(sc.should_cooperate("peer"));
        // The reverse direction has no observations and must remain distinct.
        assert_eq!(
            sc.social_forecast_assessment("peer", "self", "navigation/v1")
                .disposition,
            CalibrationDisposition::NoData
        );
    }

    #[test]
    fn test_remove_agent() {
        let mut sc = SocialCoherence::default();

        // Observe agent and record interaction so both model and relationship exist
        let behavior = ContinuousHV::random(512, 0xDEAD_0001);
        let context = ContinuousHV::random(512, 0xDEAD_0002);
        sc.observe_agent("ephemeral", &behavior, &context);
        sc.record_interaction(
            "ephemeral",
            InteractionType::Cooperation,
            0.5,
            context,
            "helped",
            "thanked",
        );
        assert!(sc.get_mental_model("ephemeral").is_some());
        assert!(sc.get_relationship("ephemeral").is_some());

        let removed = sc.remove_agent("ephemeral");
        assert!(removed);
        assert!(sc.get_mental_model("ephemeral").is_none());
        assert!(sc.get_relationship("ephemeral").is_none());
        assert_eq!(sc.stats().agents_modeled, 0);
    }

    #[test]
    fn test_remove_agent_unknown() {
        let mut sc = SocialCoherence::default();
        assert!(!sc.remove_agent("nonexistent"));
    }

    #[test]
    fn test_get_allies_and_rivals() {
        let mut sc = SocialCoherence::default();

        // Build an ally
        for i in 0..10 {
            sc.record_interaction(
                "ally",
                InteractionType::Cooperation,
                0.9,
                ContinuousHV::random(512, 0xA11E_0001 + i as u64),
                "cooperated",
                "cooperated",
            );
        }

        // Build a rival
        for i in 0..10 {
            sc.record_interaction(
                "rival",
                InteractionType::Conflict,
                -0.7,
                ContinuousHV::random(512, 0xBADE_0001 + i as u64),
                "contested",
                "attacked",
            );
        }

        let allies = sc.get_allies();
        assert!(!allies.is_empty(), "Should have at least one ally");

        let rivals = sc.get_rivals();
        assert!(!rivals.is_empty(), "Should have at least one rival");
    }

    #[test]
    fn test_moral_algebra_and_empathy_coupling() {
        let mut sc = SocialCoherence::default();
        let agent_id = "external_agent";

        // Scenario 1: Agent behaves morally/cooperatively, triggering empathy and positive outcomes.
        let behavior = ContinuousHV::random(512, 0x5EED_1111);
        let context_coop = ContinuousHV::random(512, 0x1234_5678);
        sc.observe_agent(agent_id, &behavior, &context_coop);

        sc.record_interaction(
            agent_id,
            InteractionType::Cooperation,
            0.9,
            context_coop.clone(),
            "assisted",
            "thanked",
        );

        let model = sc.get_mental_model(agent_id).unwrap();
        assert!(model.emotional_state.trust_toward_us > 0.5);
        assert!(model.emotional_state.valence > 0.0);
        assert!(sc.should_cooperate(agent_id));

        // Scenario 2: Agent acts in conflict, indicating a moral/empathic violation.
        sc.record_interaction(
            agent_id,
            InteractionType::Conflict,
            -0.8,
            context_coop,
            "offered_hand",
            "slapped",
        );

        let model_after = sc.get_mental_model(agent_id).unwrap();
        assert!(model_after.emotional_state.trust_toward_us < 0.6);
        assert!(model_after.emotional_state.valence < 0.5);
    }
}
