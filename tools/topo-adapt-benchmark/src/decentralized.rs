//! Exact two-agent, one-decision decentralized viability reference.
//!
//! This is deliberately narrower than a generic Dec-POMDP solver. Each
//! non-terminal state is one possible hidden world at the shared decision
//! boundary. Agents select messages using only their own local observation,
//! messages are visible only when delivered by the declared deadline, and
//! actions are selected from local observation plus delivered payload.
//! Nature then selects any declared disturbance outcome. All outcomes must
//! reach admissible terminal states while preserving the protected reserve.
//!
//! This small oracle is intended to validate #14349's information and
//! coordination semantics before extending to multi-step policy trees.

use std::collections::{BTreeMap, BTreeSet};

pub const MAX_TWO_AGENT_STATES: usize = 16;
pub const MAX_TWO_AGENT_ACTIONS: usize = 8;
pub const MAX_TWO_AGENT_MESSAGES: usize = 8;
pub const MAX_POLICY_INPUTS_PER_AGENT: usize = 12;
pub const MAX_POLICIES_PER_AGENT: usize = 100_000;
pub const MAX_POLICY_PAIRS: usize = 1_000_000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgentAction {
    pub id: String,
    pub cost_units: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MessageOption {
    pub id: String,
    /// The sender may select this message only when this local observation
    /// is present. This prevents a policy table from inventing private facts.
    pub observation_id: String,
    /// The only information exposed to the recipient if delivery is timely.
    pub payload_id: String,
    pub delay_units: u64,
    pub cost_units: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgentSpec {
    pub id: String,
    pub observation_ids: Vec<String>,
    pub actions: Vec<AgentAction>,
    pub outgoing_messages: Vec<MessageOption>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JointOutcome {
    pub disturbance_id: String,
    pub next_state_id: String,
    pub resource_debit_units: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JointTransition {
    pub action_a_id: String,
    pub action_b_id: String,
    /// Complete finite adversarial support for this joint action in this state.
    pub outcomes: Vec<JointOutcome>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OperationalState {
    pub id: String,
    /// Information visible to the centralized reference controller.
    pub central_observation_id: String,
    /// Private observation for agent A, then agent B.
    pub local_observation_ids: [String; 2],
    pub admissible: bool,
    pub terminal: bool,
    pub maintenance_cost_units: u64,
    pub transitions: Vec<JointTransition>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TwoAgentGame {
    pub communication_deadline_units: u64,
    pub budget_limit_units: u64,
    pub minimum_terminal_reserve_units: u64,
    pub agents: [AgentSpec; 2],
    /// Includes all possible non-terminal initial worlds and all terminal
    /// successors. Every non-terminal state belongs to the initial support.
    pub states: Vec<OperationalState>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgentPolicyWitness {
    /// Local observation -> selected outgoing message ID; None means silence.
    pub message_by_observation: BTreeMap<String, Option<String>>,
    /// (local observation, delivered incoming payload) -> local action ID.
    pub action_by_signal: BTreeMap<(String, Option<String>), String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecentralizedWitness {
    pub agents: [AgentPolicyWitness; 2],
    /// Maximum message cost over any possible initial hidden world.
    pub worst_case_message_cost_units: u64,
    /// Maximum number of messages sent in any possible initial hidden world.
    pub worst_case_messages_sent: u64,
    /// Maximum total action, message, maintenance and disturbance debit.
    pub worst_case_total_debit_units: u64,
    /// Minimum budget left after any admitted terminal outcome.
    pub minimum_terminal_remaining_units: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TwoAgentViabilityReport {
    pub centralized_viable_by_state: BTreeMap<String, bool>,
    pub all_initial_states_centrally_viable: bool,
    /// True only when one pair of local policy tables works for every
    /// non-terminal state in the declared initial support.
    pub all_initial_states_decentralized_viable: bool,
    /// Centralized upper bound is viable across the support while no
    /// decentralized policy pair can preserve all outcomes.
    pub centralized_decentralized_gap: bool,
    pub policy_pairs_examined: u64,
    pub decentralized_witness: Option<DecentralizedWitness>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct AgentPolicy {
    message_by_observation: BTreeMap<String, Option<String>>,
    action_by_signal: BTreeMap<(String, Option<String>), String>,
}

impl AgentPolicy {
    fn empty() -> Self {
        Self {
            message_by_observation: BTreeMap::new(),
            action_by_signal: BTreeMap::new(),
        }
    }

    fn witness(&self) -> AgentPolicyWitness {
        AgentPolicyWitness {
            message_by_observation: self.message_by_observation.clone(),
            action_by_signal: self.action_by_signal.clone(),
        }
    }
}

#[derive(Clone, Debug)]
struct MessagePolicyRow {
    observation_id: String,
    choices: Vec<Option<String>>,
}

#[derive(Clone, Debug)]
struct ActionPolicyRow {
    observation_id: String,
    incoming_payload_id: Option<String>,
    choices: Vec<String>,
}

#[derive(Clone, Debug)]
struct AgentPolicySpace {
    message_rows: Vec<MessagePolicyRow>,
    action_rows: Vec<ActionPolicyRow>,
}

impl TwoAgentGame {
    pub fn validate(&self) -> Result<(), String> {
        if self.states.is_empty() || self.states.len() > MAX_TWO_AGENT_STATES {
            return Err("two_agent_state_count_out_of_bounds".to_string());
        }
        if self.budget_limit_units > 128 {
            return Err("two_agent_budget_limit_exceeded".to_string());
        }
        if self.minimum_terminal_reserve_units > self.budget_limit_units {
            return Err("terminal_reserve_exceeds_budget_limit".to_string());
        }

        for (agent_index, agent) in self.agents.iter().enumerate() {
            if agent.id.trim().is_empty() {
                return Err(format!("agent_{agent_index}_id_empty"));
            }
            if agent.observation_ids.is_empty() {
                return Err(format!("agent_{}_has_no_observations", agent.id));
            }
            if agent.actions.is_empty() || agent.actions.len() > MAX_TWO_AGENT_ACTIONS {
                return Err(format!("agent_{}_action_count_out_of_bounds", agent.id));
            }
            if agent.outgoing_messages.len() > MAX_TWO_AGENT_MESSAGES {
                return Err(format!("agent_{}_message_count_out_of_bounds", agent.id));
            }

            let mut observations = BTreeSet::new();
            for observation_id in &agent.observation_ids {
                if observation_id.trim().is_empty() || !observations.insert(observation_id.clone()) {
                    return Err(format!("agent_{}_invalid_or_duplicate_observation", agent.id));
                }
            }

            let mut action_ids = BTreeSet::new();
            for action in &agent.actions {
                if action.id.trim().is_empty() || !action_ids.insert(action.id.clone()) {
                    return Err(format!("agent_{}_invalid_or_duplicate_action", agent.id));
                }
            }

            let mut message_ids = BTreeSet::new();
            let mut payload_ids = BTreeSet::new();
            for message in &agent.outgoing_messages {
                if message.id.trim().is_empty()
                    || message.payload_id.trim().is_empty()
                    || !message_ids.insert(message.id.clone())
                    || !payload_ids.insert(message.payload_id.clone())
                    || !observations.contains(&message.observation_id)
                {
                    return Err(format!("agent_{}_invalid_message_catalog", agent.id));
                }
            }
        }

        let mut state_ids = BTreeSet::new();
        let mut initial_count = 0usize;
        let mut terminal_count = 0usize;
        for state in &self.states {
            if state.id.trim().is_empty() || !state_ids.insert(state.id.clone()) {
                return Err("invalid_or_duplicate_state_id".to_string());
            }
            if state.central_observation_id.trim().is_empty() {
                return Err(format!("{}:central_observation_empty", state.id));
            }
            if state.terminal {
                terminal_count += 1;
                if !state.transitions.is_empty() {
                    return Err(format!("{}:terminal_state_has_transitions", state.id));
                }
            } else {
                initial_count += 1;
                if state.transitions.is_empty() {
                    return Err(format!("{}:initial_state_has_no_joint_transitions", state.id));
                }
                for agent_index in 0..2 {
                    if !self.agents[agent_index]
                        .observation_ids
                        .contains(&state.local_observation_ids[agent_index])
                    {
                        return Err(format!(
                            "{}:unknown_local_observation_for_agent_{}",
                            state.id, agent_index
                        ));
                    }
                }
            }

            let mut joint_pairs = BTreeSet::new();
            for transition in &state.transitions {
                if !self.agents[0]
                    .actions
                    .iter()
                    .any(|action| action.id == transition.action_a_id)
                    || !self.agents[1]
                        .actions
                        .iter()
                        .any(|action| action.id == transition.action_b_id)
                {
                    return Err(format!("{}:joint_transition_uses_unknown_action", state.id));
                }
                if !joint_pairs.insert((
                    transition.action_a_id.as_str(),
                    transition.action_b_id.as_str(),
                )) {
                    return Err(format!("{}:duplicate_joint_action_transition", state.id));
                }
                if transition.outcomes.is_empty() {
                    return Err(format!("{}:joint_transition_has_no_disturbance_outcomes", state.id));
                }
                let mut disturbance_ids = BTreeSet::new();
                for outcome in &transition.outcomes {
                    if outcome.disturbance_id.trim().is_empty()
                        || !disturbance_ids.insert(outcome.disturbance_id.clone())
                    {
                        return Err(format!("{}:invalid_or_duplicate_disturbance_id", state.id));
                    }
                    if !self.states.iter().any(|next| {
                        next.id == outcome.next_state_id && next.terminal
                    }) {
                        return Err(format!(
                            "{}:outcome_successor_must_be_a_declared_terminal_state",
                            state.id
                        ));
                    }
                }
            }
        }

        if initial_count == 0 || terminal_count == 0 {
            return Err("game_requires_initial_and_terminal_states".to_string());
        }
        Ok(())
    }

    /// Solve the exact one-decision centralized and decentralized references.
    /// Enumeration caps fail closed with an error; no partial result is returned.
    pub fn solve_two_agent_one_step(&self) -> Result<TwoAgentViabilityReport, String> {
        self.validate()?;
        let centralized_viable_by_state = self.solve_centralized_reference();
        let all_initial_states_centrally_viable =
            centralized_viable_by_state.values().all(|viable| *viable);

        let space_a = self.policy_space(0)?;
        let space_b = self.policy_space(1)?;
        let policies_a = enumerate_agent_policies(&space_a)?;
        let policies_b = enumerate_agent_policies(&space_b)?;
        let pair_count = policies_a
            .len()
            .checked_mul(policies_b.len())
            .ok_or_else(|| "policy_pair_count_overflow".to_string())?;
        if pair_count > MAX_POLICY_PAIRS {
            return Err("policy_pair_enumeration_cap_exceeded".to_string());
        }

        let mut policy_pairs_examined = 0u64;
        let mut best: Option<(u64, u64, u64, String, AgentPolicy, AgentPolicy)> = None;

        for policy_a in &policies_a {
            for policy_b in &policies_b {
                policy_pairs_examined = policy_pairs_examined
                    .checked_add(1)
                    .ok_or_else(|| "policy_pair_counter_overflow".to_string())?;
                let Some((message_cost, message_count, total_debit)) =
                    self.evaluate_decentralized_pair(policy_a, policy_b)
                else {
                    continue;
                };
                let signature = format!("{policy_a:?}|{policy_b:?}");
                let candidate = (
                    message_cost,
                    message_count,
                    total_debit,
                    signature,
                    policy_a.clone(),
                    policy_b.clone(),
                );
                let improves = best.as_ref().is_none_or(|current| {
                    (&candidate.0, &candidate.1, &candidate.2, &candidate.3)
                        < (&current.0, &current.1, &current.2, &current.3)
                });
                if improves {
                    best = Some(candidate);
                }
            }
        }

        let decentralized_witness = best.map(
            |(message_cost, message_count, total_debit, _signature, policy_a, policy_b)| {
                DecentralizedWitness {
                    agents: [policy_a.witness(), policy_b.witness()],
                    worst_case_message_cost_units: message_cost,
                    worst_case_messages_sent: message_count,
                    worst_case_total_debit_units: total_debit,
                    minimum_terminal_remaining_units: self.budget_limit_units - total_debit,
                }
            },
        );
        let all_initial_states_decentralized_viable = decentralized_witness.is_some();

        Ok(TwoAgentViabilityReport {
            centralized_viable_by_state,
            all_initial_states_centrally_viable,
            all_initial_states_decentralized_viable,
            centralized_decentralized_gap: all_initial_states_centrally_viable
                && !all_initial_states_decentralized_viable,
            policy_pairs_examined,
            decentralized_witness,
        })
    }

    fn solve_centralized_reference(&self) -> BTreeMap<String, bool> {
        let mut groups: BTreeMap<&str, Vec<&OperationalState>> = BTreeMap::new();
        for state in self.states.iter().filter(|state| !state.terminal) {
            groups
                .entry(state.central_observation_id.as_str())
                .or_default()
                .push(state);
        }

        let mut result = BTreeMap::new();
        for states in groups.values() {
            let mut group_viable = false;
            'joint_actions: for action_a in &self.agents[0].actions {
                for action_b in &self.agents[1].actions {
                    if states.iter().all(|state| {
                        self.joint_action_preserves_state(
                            state,
                            &action_a.id,
                            &action_b.id,
                            0,
                        )
                    }) {
                        group_viable = true;
                        break 'joint_actions;
                    }
                }
            }
            for state in states {
                result.insert(state.id.clone(), group_viable);
            }
        }
        result
    }

    fn joint_action_resource_bounds(
        &self,
        state: &OperationalState,
        action_a_id: &str,
        action_b_id: &str,
        message_cost_units: u64,
    ) -> Option<(u64, u64)> {
        if !state.admissible {
            return None;
        }
        let action_a = self.agents[0]
            .actions
            .iter()
            .find(|action| action.id == action_a_id)?;
        let action_b = self.agents[1]
            .actions
            .iter()
            .find(|action| action.id == action_b_id)?;
        let transition = state.transitions.iter().find(|transition| {
            transition.action_a_id == action_a_id && transition.action_b_id == action_b_id
        })?;

        let fixed_debit = state
            .maintenance_cost_units
            .checked_add(message_cost_units)?
            .checked_add(action_a.cost_units)?
            .checked_add(action_b.cost_units)?;
        if fixed_debit > self.budget_limit_units {
            return None;
        }

        let mut worst_total_debit = 0u64;
        let mut minimum_terminal_remaining = self.budget_limit_units;
        for outcome in &transition.outcomes {
            let next_state = self
                .states
                .iter()
                .find(|next| next.id == outcome.next_state_id)?;
            let total_debit = fixed_debit.checked_add(outcome.resource_debit_units)?;
            if !next_state.admissible
                || !next_state.terminal
                || total_debit > self.budget_limit_units
            {
                return None;
            }
            let remaining = self.budget_limit_units - total_debit;
            if remaining < self.minimum_terminal_reserve_units {
                return None;
            }
            worst_total_debit = worst_total_debit.max(total_debit);
            minimum_terminal_remaining = minimum_terminal_remaining.min(remaining);
        }
        Some((worst_total_debit, minimum_terminal_remaining))
    }

    fn joint_action_preserves_state(
        &self,
        state: &OperationalState,
        action_a_id: &str,
        action_b_id: &str,
        message_cost_units: u64,
    ) -> bool {
        self.joint_action_resource_bounds(
            state,
            action_a_id,
            action_b_id,
            message_cost_units,
        )
        .is_some()
    }

    fn policy_space(&self, agent_index: usize) -> Result<AgentPolicySpace, String> {
        let agent = &self.agents[agent_index];
        let other = &self.agents[1 - agent_index];

        let mut observation_ids = agent.observation_ids.clone();
        observation_ids.sort();

        let mut message_rows = Vec::new();
        for observation_id in &observation_ids {
            let mut choices = vec![None];
            let mut matching: Vec<&MessageOption> = agent
                .outgoing_messages
                .iter()
                .filter(|message| message.observation_id.as_str() == observation_id.as_str())
                .collect();
            matching.sort_by(|left, right| left.id.cmp(&right.id));
            choices.extend(matching.into_iter().map(|message| Some(message.id.clone())));
            message_rows.push(MessagePolicyRow {
                observation_id: observation_id.clone(),
                choices,
            });
        }

        let incoming_payloads: BTreeSet<String> = other
            .outgoing_messages
            .iter()
            .filter(|message| message.delay_units <= self.communication_deadline_units)
            .map(|message| message.payload_id.clone())
            .collect();
        let mut incoming_signals = vec![None];
        incoming_signals.extend(incoming_payloads.iter().cloned().map(Some));

        let mut action_rows = Vec::new();
        for observation_id in &observation_ids {
            for incoming_payload_id in &incoming_signals {
                let mut choices: Vec<String> =
                    agent.actions.iter().map(|action| action.id.clone()).collect();
                choices.sort();
                action_rows.push(ActionPolicyRow {
                    observation_id: observation_id.clone(),
                    incoming_payload_id: incoming_payload_id.clone(),
                    choices,
                });
            }
        }

        if message_rows.len() + action_rows.len() > MAX_POLICY_INPUTS_PER_AGENT {
            return Err(format!(
                "agent_{}_policy_input_cap_exceeded",
                agent.id
            ));
        }
        Ok(AgentPolicySpace {
            message_rows,
            action_rows,
        })
    }

    fn evaluate_decentralized_pair(
        &self,
        policy_a: &AgentPolicy,
        policy_b: &AgentPolicy,
    ) -> Option<(u64, u64, u64)> {
        let policies = [policy_a, policy_b];
        let mut worst_case_message_cost = 0u64;
        let mut worst_case_message_count = 0u64;
        let mut worst_case_total_debit = 0u64;

        for state in self.states.iter().filter(|state| !state.terminal) {
            if !state.admissible {
                return None;
            }

            let mut selected_messages: [Option<&MessageOption>; 2] = [None, None];
            let mut message_cost = 0u64;
            let mut message_count = 0u64;
            for agent_index in 0..2 {
                let observation_id = &state.local_observation_ids[agent_index];
                let selected_id = policies[agent_index]
                    .message_by_observation
                    .get(observation_id)?;
                if let Some(message_id) = selected_id {
                    let message = self.agents[agent_index]
                        .outgoing_messages
                        .iter()
                        .find(|message| message.id == *message_id)?;
                    if message.observation_id.as_str() != observation_id.as_str() {
                        return None;
                    }
                    selected_messages[agent_index] = Some(message);
                    message_cost = message_cost.checked_add(message.cost_units)?;
                    message_count = message_count.checked_add(1)?;
                }
            }

            let incoming_for_a = selected_messages[1]
                .filter(|message| {
                    message.delay_units <= self.communication_deadline_units
                })
                .map(|message| message.payload_id.clone());
            let incoming_for_b = selected_messages[0]
                .filter(|message| {
                    message.delay_units <= self.communication_deadline_units
                })
                .map(|message| message.payload_id.clone());

            let action_a_id = policies[0]
                .action_by_signal
                .get(&(state.local_observation_ids[0].clone(), incoming_for_a))?;
            let action_b_id = policies[1]
                .action_by_signal
                .get(&(state.local_observation_ids[1].clone(), incoming_for_b))?;

            let Some((total_debit, _remaining)) = self.joint_action_resource_bounds(
                state,
                action_a_id,
                action_b_id,
                message_cost,
            ) else {
                return None;
            };
            worst_case_message_cost = worst_case_message_cost.max(message_cost);
            worst_case_message_count = worst_case_message_count.max(message_count);
            worst_case_total_debit = worst_case_total_debit.max(total_debit);
        }

        Some((worst_case_message_cost, worst_case_message_count, worst_case_total_debit))
    }
}

fn enumerate_agent_policies(space: &AgentPolicySpace) -> Result<Vec<AgentPolicy>, String> {
    let mut policies = Vec::new();
    enumerate_agent_policies_at(space, 0, AgentPolicy::empty(), &mut policies)?;
    if policies.is_empty() {
        return Err("empty_agent_policy_space".to_string());
    }
    Ok(policies)
}

fn enumerate_agent_policies_at(
    space: &AgentPolicySpace,
    row_index: usize,
    current: AgentPolicy,
    output: &mut Vec<AgentPolicy>,
) -> Result<(), String> {
    if row_index < space.message_rows.len() {
        let row = &space.message_rows[row_index];
        for choice in &row.choices {
            let mut next = current.clone();
            next.message_by_observation
                .insert(row.observation_id.clone(), choice.clone());
            enumerate_agent_policies_at(space, row_index + 1, next, output)?;
        }
        return Ok(());
    }

    let action_index = row_index - space.message_rows.len();
    if action_index < space.action_rows.len() {
        let row = &space.action_rows[action_index];
        for choice in &row.choices {
            let mut next = current.clone();
            next.action_by_signal.insert(
                (
                    row.observation_id.clone(),
                    row.incoming_payload_id.clone(),
                ),
                choice.clone(),
            );
            enumerate_agent_policies_at(space, row_index + 1, next, output)?;
        }
        return Ok(());
    }

    if output.len() >= MAX_POLICIES_PER_AGENT {
        return Err("agent_policy_enumeration_cap_exceeded".to_string());
    }
    output.push(current);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn action(id: &str) -> AgentAction {
        AgentAction {
            id: id.to_string(),
            cost_units: 0,
        }
    }

    fn message(
        id: &str,
        observation_id: &str,
        payload_id: &str,
        delay_units: u64,
    ) -> MessageOption {
        MessageOption {
            id: id.to_string(),
            observation_id: observation_id.to_string(),
            payload_id: payload_id.to_string(),
            delay_units,
            cost_units: 1,
        }
    }

    fn transition(action_a_id: &str, next_state_id: &str) -> JointTransition {
        JointTransition {
            action_a_id: action_a_id.to_string(),
            action_b_id: "hold".to_string(),
            outcomes: vec![JointOutcome {
                disturbance_id: "declared-outcome".to_string(),
                next_state_id: next_state_id.to_string(),
                resource_debit_units: 0,
            }],
        }
    }

    fn terminal(id: &str, admissible: bool) -> OperationalState {
        OperationalState {
            id: id.to_string(),
            central_observation_id: format!("terminal-{id}"),
            local_observation_ids: ["unused-a".to_string(), "unused-b".to_string()],
            admissible,
            terminal: true,
            maintenance_cost_units: 0,
            transitions: Vec::new(),
        }
    }

    fn game(
        message_delay: u64,
        budget_limit_units: u64,
        terminal_reserve: u64,
        common_central_observation: bool,
        same_action_works: bool,
    ) -> TwoAgentGame {
        let agents = [
            AgentSpec {
                id: "agent-a".to_string(),
                observation_ids: vec!["ambiguous".to_string()],
                actions: vec![action("left"), action("right")],
                outgoing_messages: Vec::new(),
            },
            AgentSpec {
                id: "agent-b".to_string(),
                observation_ids: vec!["observation-a".to_string(), "observation-b".to_string()],
                actions: vec![action("hold")],
                outgoing_messages: vec![
                    message("send-left", "observation-a", "payload-left", message_delay),
                    message("send-right", "observation-b", "payload-right", message_delay),
                ],
            },
        ];

        let state_b_action_for_agent_a = if same_action_works { "left" } else { "right" };
        let state_a = OperationalState {
            id: "hidden-a".to_string(),
            central_observation_id: if common_central_observation {
                "shared-global-view".to_string()
            } else {
                "global-a".to_string()
            },
            local_observation_ids: ["ambiguous".to_string(), "observation-a".to_string()],
            admissible: true,
            terminal: false,
            maintenance_cost_units: 0,
            transitions: vec![transition("left", "terminal-a")],
        };
        let state_b = OperationalState {
            id: "hidden-b".to_string(),
            central_observation_id: if common_central_observation {
                "shared-global-view".to_string()
            } else {
                "global-b".to_string()
            },
            local_observation_ids: ["ambiguous".to_string(), "observation-b".to_string()],
            admissible: true,
            terminal: false,
            maintenance_cost_units: 0,
            transitions: vec![transition(state_b_action_for_agent_a, "terminal-b")],
        };

        TwoAgentGame {
            communication_deadline_units: 0,
            budget_limit_units,
            minimum_terminal_reserve_units: terminal_reserve,
            agents,
            states: vec![
                state_a,
                state_b,
                terminal("terminal-a", true),
                terminal("terminal-b", true),
            ],
        }
    }

    #[derive(Clone)]
    struct ReferencePolicy {
        messages: BTreeMap<String, Option<String>>,
        actions: BTreeMap<(String, Option<String>), String>,
    }

    fn reference_message_tables(
        agent: &AgentSpec,
        observations: &[String],
        index: usize,
        current: &mut BTreeMap<String, Option<String>>,
        output: &mut Vec<BTreeMap<String, Option<String>>>,
    ) {
        if index == observations.len() {
            output.push(current.clone());
            return;
        }

        let observation_id = &observations[index];
        current.insert(observation_id.clone(), None);
        reference_message_tables(agent, observations, index + 1, current, output);

        let mut matching: Vec<&MessageOption> = agent
            .outgoing_messages
            .iter()
            .filter(|message| message.observation_id.as_str() == observation_id.as_str())
            .collect();
        matching.sort_by(|left, right| left.id.cmp(&right.id));
        for message in matching {
            current.insert(observation_id.clone(), Some(message.id.clone()));
            reference_message_tables(agent, observations, index + 1, current, output);
        }
        current.remove(observation_id);
    }

    fn reference_action_tables(
        agent: &AgentSpec,
        signals: &[(String, Option<String>)],
        index: usize,
        current: &mut BTreeMap<(String, Option<String>), String>,
        output: &mut Vec<BTreeMap<(String, Option<String>), String>>,
    ) {
        if index == signals.len() {
            output.push(current.clone());
            return;
        }

        let signal = signals[index].clone();
        let mut actions: Vec<&AgentAction> = agent.actions.iter().collect();
        actions.sort_by(|left, right| left.id.cmp(&right.id));
        for action in actions {
            current.insert(signal.clone(), action.id.clone());
            reference_action_tables(agent, signals, index + 1, current, output);
        }
        current.remove(&signal);
    }

    /// Test-only exhaustive policy-table generator. It deliberately does not
    /// call the implementation's policy_space or enumerate_agent_policies.
    fn independent_reference_policies(
        game: &TwoAgentGame,
        agent_index: usize,
    ) -> Vec<ReferencePolicy> {
        let agent = &game.agents[agent_index];
        let other = &game.agents[1 - agent_index];
        let mut observations = agent.observation_ids.clone();
        observations.sort();
        observations.dedup();

        let mut message_tables = Vec::new();
        reference_message_tables(
            agent,
            &observations,
            0,
            &mut BTreeMap::new(),
            &mut message_tables,
        );

        let mut payloads: Vec<String> = other
            .outgoing_messages
            .iter()
            .filter(|message| message.delay_units <= game.communication_deadline_units)
            .map(|message| message.payload_id.clone())
            .collect();
        payloads.sort();
        payloads.dedup();

        let mut signals = Vec::new();
        for observation_id in &observations {
            signals.push((observation_id.clone(), None));
            for payload in &payloads {
                signals.push((observation_id.clone(), Some(payload.clone())));
            }
        }

        let mut action_tables = Vec::new();
        reference_action_tables(
            agent,
            &signals,
            0,
            &mut BTreeMap::new(),
            &mut action_tables,
        );

        let mut policies = Vec::new();
        for messages in message_tables {
            for actions in &action_tables {
                policies.push(ReferencePolicy {
                    messages: messages.clone(),
                    actions: actions.clone(),
                });
                assert!(
                    policies.len() <= MAX_POLICIES_PER_AGENT,
                    "test reference policy cap exceeded"
                );
            }
        }
        policies
    }

    /// Independently evaluate one pair of local policy tables directly from
    /// the declared game rows. This does not call the implementation's
    /// action-preservation or message-evaluation helpers.
    fn independent_reference_pair_viable(
        game: &TwoAgentGame,
        policy_a: &ReferencePolicy,
        policy_b: &ReferencePolicy,
    ) -> bool {
        let policies = [policy_a, policy_b];

        for state in game.states.iter().filter(|state| !state.terminal) {
            if !state.admissible {
                return false;
            }

            let mut selected_messages: [Option<&MessageOption>; 2] = [None, None];
            let mut message_debit = 0u64;
            for index in 0..2 {
                let observation_id = &state.local_observation_ids[index];
                let Some(message_id) = policies[index].messages.get(observation_id) else {
                    return false;
                };
                if let Some(message_id) = message_id {
                    let Some(message) = game.agents[index]
                        .outgoing_messages
                        .iter()
                        .find(|candidate| candidate.id.as_str() == message_id.as_str())
                    else {
                        return false;
                    };
                    if message.observation_id.as_str() != observation_id.as_str() {
                        return false;
                    }
                    let Some(next_debit) = message_debit.checked_add(message.cost_units) else {
                        return false;
                    };
                    message_debit = next_debit;
                    selected_messages[index] = Some(message);
                }
            }

            let message_to_a = selected_messages[1]
                .filter(|message| message.delay_units <= game.communication_deadline_units)
                .map(|message| message.payload_id.clone());
            let message_to_b = selected_messages[0]
                .filter(|message| message.delay_units <= game.communication_deadline_units)
                .map(|message| message.payload_id.clone());

            let Some(action_a_id) = policies[0]
                .actions
                .get(&(state.local_observation_ids[0].clone(), message_to_a))
            else {
                return false;
            };
            let Some(action_b_id) = policies[1]
                .actions
                .get(&(state.local_observation_ids[1].clone(), message_to_b))
            else {
                return false;
            };

            let Some(action_a) = game.agents[0]
                .actions
                .iter()
                .find(|action| action.id.as_str() == action_a_id.as_str())
            else {
                return false;
            };
            let Some(action_b) = game.agents[1]
                .actions
                .iter()
                .find(|action| action.id.as_str() == action_b_id.as_str())
            else {
                return false;
            };
            let Some(transition) = state.transitions.iter().find(|candidate| {
                candidate.action_a_id.as_str() == action_a_id.as_str()
                    && candidate.action_b_id.as_str() == action_b_id.as_str()
            }) else {
                return false;
            };

            let Some(fixed_debit) = state
                .maintenance_cost_units
                .checked_add(message_debit)
                .and_then(|value| value.checked_add(action_a.cost_units))
                .and_then(|value| value.checked_add(action_b.cost_units))
            else {
                return false;
            };

            for outcome in &transition.outcomes {
                let Some(next_state) = game
                    .states
                    .iter()
                    .find(|candidate| candidate.id.as_str() == outcome.next_state_id.as_str())
                else {
                    return false;
                };
                let Some(total_debit) = fixed_debit.checked_add(outcome.resource_debit_units) else {
                    return false;
                };
                if !next_state.terminal
                    || !next_state.admissible
                    || total_debit > game.budget_limit_units
                    || game.budget_limit_units - total_debit
                        < game.minimum_terminal_reserve_units
                {
                    return false;
                }
            }
        }
        true
    }

    fn independent_reference_joint_action_viable(
        game: &TwoAgentGame,
        state: &OperationalState,
        action_a_id: &str,
        action_b_id: &str,
    ) -> bool {
        if !state.admissible {
            return false;
        }
        let Some(action_a) = game.agents[0]
            .actions
            .iter()
            .find(|action| action.id.as_str() == action_a_id)
        else {
            return false;
        };
        let Some(action_b) = game.agents[1]
            .actions
            .iter()
            .find(|action| action.id.as_str() == action_b_id)
        else {
            return false;
        };
        let Some(transition) = state.transitions.iter().find(|candidate| {
            candidate.action_a_id.as_str() == action_a_id
                && candidate.action_b_id.as_str() == action_b_id
        }) else {
            return false;
        };
        let Some(fixed_debit) = state
            .maintenance_cost_units
            .checked_add(action_a.cost_units)
            .and_then(|value| value.checked_add(action_b.cost_units))
        else {
            return false;
        };
        for outcome in &transition.outcomes {
            let Some(next_state) = game
                .states
                .iter()
                .find(|candidate| candidate.id.as_str() == outcome.next_state_id.as_str())
            else {
                return false;
            };
            let Some(total_debit) = fixed_debit.checked_add(outcome.resource_debit_units) else {
                return false;
            };
            if !next_state.terminal
                || !next_state.admissible
                || total_debit > game.budget_limit_units
                || game.budget_limit_units - total_debit
                    < game.minimum_terminal_reserve_units
            {
                return false;
            }
        }
        true
    }

    fn independent_reference_centralized_by_state(
        game: &TwoAgentGame,
    ) -> BTreeMap<String, bool> {
        let mut groups: BTreeMap<&str, Vec<&OperationalState>> = BTreeMap::new();
        for state in game.states.iter().filter(|state| !state.terminal) {
            groups
                .entry(state.central_observation_id.as_str())
                .or_default()
                .push(state);
        }

        let mut result = BTreeMap::new();
        for states in groups.values() {
            let group_viable = game.agents[0].actions.iter().any(|action_a| {
                game.agents[1].actions.iter().any(|action_b| {
                    states.iter().all(|state| {
                        independent_reference_joint_action_viable(
                            game,
                            state,
                            action_a.id.as_str(),
                            action_b.id.as_str(),
                        )
                    })
                })
            });
            for state in states {
                result.insert(state.id.clone(), group_viable);
            }
        }
        result
    }

    fn independent_reference_has_decentralized_policy(game: &TwoAgentGame) -> bool {
        let policies_a = independent_reference_policies(game, 0);
        let policies_b = independent_reference_policies(game, 1);
        for policy_a in &policies_a {
            for policy_b in &policies_b {
                if independent_reference_pair_viable(game, policy_a, policy_b) {
                    return true;
                }
            }
        }
        false
    }

    #[test]
    fn centralized_viability_does_not_imply_decentralized_viability() {
        let input = game(1, 2, 0, false, false);
        let report = input.solve_two_agent_one_step().expect("valid game");
        assert!(report.all_initial_states_centrally_viable);
        assert!(!report.all_initial_states_decentralized_viable);
        assert!(report.centralized_decentralized_gap);
    }

    #[test]
    fn timely_targeted_message_restores_decentralized_viability() {
        let input = game(0, 2, 0, false, false);
        let report = input.solve_two_agent_one_step().expect("valid game");
        assert!(report.all_initial_states_centrally_viable);
        assert!(report.all_initial_states_decentralized_viable);
        let witness = report.decentralized_witness.expect("decentralized witness");
        assert_eq!(witness.worst_case_message_cost_units, 1);
        assert_eq!(witness.worst_case_messages_sent, 1);
        assert_eq!(witness.worst_case_total_debit_units, 1);
        assert_eq!(witness.minimum_terminal_remaining_units, 1);
        assert_eq!(
            witness.agents[0]
                .action_by_signal
                .get(&("ambiguous".to_string(), Some("payload-left".to_string()))),
            Some(&"left".to_string())
        );
    }

    #[test]
    fn message_after_commitment_deadline_does_not_reveal_private_observation() {
        let input = game(1, 2, 0, false, false);
        let report = input.solve_two_agent_one_step().expect("valid game");
        assert!(!report.all_initial_states_decentralized_viable);
        assert!(report.decentralized_witness.is_none());
    }

    #[test]
    fn communication_cannot_consume_the_protected_terminal_reserve() {
        let input = game(0, 1, 1, false, false);
        let report = input.solve_two_agent_one_step().expect("valid game");
        assert!(report.all_initial_states_centrally_viable);
        assert!(!report.all_initial_states_decentralized_viable);
    }

    #[test]
    fn no_communication_is_preferred_when_local_actions_already_suffice() {
        let input = game(0, 2, 0, false, true);
        let report = input.solve_two_agent_one_step().expect("valid game");
        let witness = report.decentralized_witness.expect("local witness");
        assert_eq!(witness.worst_case_message_cost_units, 0);
        assert_eq!(witness.worst_case_messages_sent, 0);
    }

    #[test]
    fn action_maintenance_and_disturbance_debits_are_cumulative() {
        let mut input = game(0, 5, 1, false, true);
        input.agents[0]
            .actions
            .iter_mut()
            .find(|action| action.id == "left")
            .expect("left action")
            .cost_units = 1;
        input.agents[1]
            .actions
            .iter_mut()
            .find(|action| action.id == "hold")
            .expect("hold action")
            .cost_units = 1;
        for state in input.states.iter_mut().filter(|state| !state.terminal) {
            state.maintenance_cost_units = 1;
            state.transitions[0].outcomes[0].resource_debit_units = 1;
        }

        let report = input.solve_two_agent_one_step().expect("valid game");
        let witness = report.decentralized_witness.expect("budget-feasible policy");
        assert_eq!(witness.worst_case_total_debit_units, 4);
        assert_eq!(witness.minimum_terminal_remaining_units, 1);

        input.budget_limit_units = 4;
        let exhausted = input.solve_two_agent_one_step().expect("valid game");
        assert!(!exhausted.all_initial_states_decentralized_viable);
    }

    #[test]
    fn region_and_action_input_permutations_preserve_exact_report() {
        let first = game(0, 2, 0, false, false);
        let first_report = first.solve_two_agent_one_step().expect("valid first game");

        let mut permuted = first.clone();
        permuted.states.reverse();
        permuted.agents[0].actions.reverse();
        permuted.agents[1].actions.reverse();
        permuted.agents[1].outgoing_messages.reverse();
        permuted.agents[0].observation_ids.reverse();
        permuted.agents[1].observation_ids.reverse();

        let permuted_report = permuted
            .solve_two_agent_one_step()
            .expect("valid permuted game");
        assert_eq!(first_report, permuted_report);
    }

    #[test]
    fn centralized_reference_respects_its_own_observation_partition() {
        let input = game(0, 2, 0, true, false);
        let report = input.solve_two_agent_one_step().expect("valid game");
        assert!(!report.all_initial_states_centrally_viable);
        assert!(report
            .centralized_viable_by_state
            .values()
            .all(|viable| !*viable));
    }

    #[test]
    fn inadmissible_disturbance_successor_rejects_the_joint_action() {
        let mut input = game(0, 2, 0, false, false);
        let root = input
            .states
            .iter_mut()
            .find(|state| state.id == "hidden-a")
            .expect("root");
        root.transitions[0].outcomes.push(JointOutcome {
            disturbance_id: "adverse".to_string(),
            next_state_id: "terminal-unsafe".to_string(),
            resource_debit_units: 0,
        });
        input.states.push(terminal("terminal-unsafe", false));
        let report = input.solve_two_agent_one_step().expect("valid support");
        assert!(!report.all_initial_states_centrally_viable);
        assert!(!report.all_initial_states_decentralized_viable);
    }

    #[test]
    fn independent_policy_table_reference_matches_solver_on_tiny_parameter_sweep() {
        for message_delay in [0_u64, 1] {
            for budget in 0_u64..=3 {
                for reserve in 0_u64..=budget {
                    for common_central_observation in [false, true] {
                        for same_action_works in [false, true] {
                            let input = game(
                                message_delay,
                                budget,
                                reserve,
                                common_central_observation,
                                same_action_works,
                            );
                            let implementation = input
                                .solve_two_agent_one_step()
                                .expect("valid parameterized game");
                            let independent_central =
                                independent_reference_centralized_by_state(&input);
                            let independent_decentralized =
                                independent_reference_has_decentralized_policy(&input);
                            assert_eq!(
                                implementation.centralized_viable_by_state,
                                independent_central,
                                "centralized reference: delay={message_delay}, budget={budget}, reserve={reserve}, central_alias={common_central_observation}, shared_action={same_action_works}"
                            );
                            assert_eq!(
                                implementation.all_initial_states_decentralized_viable,
                                independent_decentralized,
                                "decentralized reference: delay={message_delay}, budget={budget}, reserve={reserve}, central_alias={common_central_observation}, shared_action={same_action_works}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn unknown_or_nonterminal_successors_fail_closed() {
        let mut input = game(0, 2, 0, false, false);
        input.states[0].transitions[0].outcomes[0].next_state_id = "missing".to_string();
        assert!(input.validate().is_err());
    }
}
