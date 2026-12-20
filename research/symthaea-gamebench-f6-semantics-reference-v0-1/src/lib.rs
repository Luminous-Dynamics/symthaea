//! Independent semantic reference for GameBench F6.
//!
//! The reference interpreter does not call production transition helpers.
//! The production crate is used only at the differential-test boundary.

use symthaea_gamebench::{
    Action, HiddenAction, HiddenMechanicsObservation, Position, SwitchEffect, TerminalStatus,
};

#[cfg(test)]
use symthaea_gamebench::{HiddenMechanicsState, HiddenMechanicsTransition};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReferenceState {
    pub position: Position,
    pub north_gate_open: bool,
    pub east_gate_open: bool,
    pub switch_used: bool,
    pub elapsed_actions: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReferenceTransition {
    pub state: ReferenceState,
    pub moved: bool,
    pub rule_intervened: bool,
    pub status: TerminalStatus,
    pub observation: HiddenMechanicsObservation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceError {
    ZeroActionLimit,
    AlreadyTerminal(TerminalStatus),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReferenceWorld {
    effect: SwitchEffect,
    maximum_actions: u32,
    state: ReferenceState,
    status: TerminalStatus,
}

impl ReferenceWorld {
    pub fn new(effect: SwitchEffect, maximum_actions: u32) -> Result<Self, ReferenceError> {
        if maximum_actions == 0 {
            return Err(ReferenceError::ZeroActionLimit);
        }
        Ok(Self {
            effect,
            maximum_actions,
            state: ReferenceState {
                position: Position::new(1, 1),
                north_gate_open: false,
                east_gate_open: false,
                switch_used: false,
                elapsed_actions: 0,
            },
            status: TerminalStatus::Running,
        })
    }

    pub const fn state(&self) -> ReferenceState {
        self.state
    }

    pub const fn status(&self) -> TerminalStatus {
        self.status
    }

    pub const fn observe(&self) -> HiddenMechanicsObservation {
        HiddenMechanicsObservation {
            position: self.state.position,
            north_gate_open: self.state.north_gate_open,
            east_gate_open: self.state.east_gate_open,
            switch_available: !self.state.switch_used
                && self.state.position.x == 1
                && self.state.position.y == 1,
            remaining_actions: self.maximum_actions - self.state.elapsed_actions,
        }
    }

    pub fn step(&mut self, action: HiddenAction) -> Result<ReferenceTransition, ReferenceError> {
        if self.status != TerminalStatus::Running {
            return Err(ReferenceError::AlreadyTerminal(self.status));
        }
        let mut moved = false;
        let mut rule_intervened = false;
        match action {
            HiddenAction::UseSwitch => {
                let available = !self.state.switch_used
                    && self.state.position.x == 1
                    && self.state.position.y == 1;
                if available {
                    match self.effect {
                        SwitchEffect::OpenNorthGate => self.state.north_gate_open = true,
                        SwitchEffect::OpenEastGate => self.state.east_gate_open = true,
                        SwitchEffect::OpenNeitherGate => {}
                    }
                    self.state.switch_used = true;
                    rule_intervened = true;
                }
            }
            HiddenAction::Move(direction) => {
                if let Some(next) = destination(self.state.position, direction) {
                    let inside = next.x < 3 && next.y < 2;
                    let closed_north = next == Position::new(1, 0) && !self.state.north_gate_open;
                    let closed_east = next == Position::new(2, 1) && !self.state.east_gate_open;
                    if inside && !closed_north && !closed_east {
                        self.state.position = next;
                        moved = true;
                    }
                }
            }
        }
        // Even blocked moves and failed switch attempts consume one action.
        self.state.elapsed_actions += 1;
        // Reaching the goal takes precedence over exhausting the budget.
        self.status = if self.state.position == Position::new(2, 0) {
            TerminalStatus::Success
        } else if self.state.elapsed_actions >= self.maximum_actions {
            TerminalStatus::ActionLimit
        } else {
            TerminalStatus::Running
        };
        Ok(ReferenceTransition {
            state: self.state,
            moved,
            rule_intervened,
            status: self.status,
            observation: self.observe(),
        })
    }
}

fn destination(position: Position, action: Action) -> Option<Position> {
    match action {
        Action::North => position
            .y
            .checked_sub(1)
            .map(|y| Position::new(position.x, y)),
        Action::East => position
            .x
            .checked_add(1)
            .map(|x| Position::new(x, position.y)),
        Action::South => position
            .y
            .checked_add(1)
            .map(|y| Position::new(position.x, y)),
        Action::West => position
            .x
            .checked_sub(1)
            .map(|x| Position::new(x, position.y)),
    }
}

#[cfg(test)]
fn state_matches(actual: HiddenMechanicsState, expected: ReferenceState) -> bool {
    actual.position == expected.position
        && actual.north_gate_open == expected.north_gate_open
        && actual.east_gate_open == expected.east_gate_open
        && actual.switch_used == expected.switch_used
        && actual.elapsed_actions == expected.elapsed_actions
}

#[cfg(test)]
fn transition_matches(actual: HiddenMechanicsTransition, expected: ReferenceTransition) -> bool {
    state_matches(actual.state, expected.state)
        && actual.moved == expected.moved
        && actual.rule_intervened == expected.rule_intervened
        && actual.status == expected.status
        && actual.observation == expected.observation
}

#[cfg(test)]
mod tests {
    use super::*;
    use symthaea_gamebench::{HiddenMechanicsError, HiddenMechanicsGame};

    const EFFECTS: [SwitchEffect; 3] = [
        SwitchEffect::OpenNorthGate,
        SwitchEffect::OpenEastGate,
        SwitchEffect::OpenNeitherGate,
    ];
    const ACTIONS: [HiddenAction; 5] = [
        HiddenAction::UseSwitch,
        HiddenAction::Move(Action::North),
        HiddenAction::Move(Action::East),
        HiddenAction::Move(Action::South),
        HiddenAction::Move(Action::West),
    ];

    fn compare(effect: SwitchEffect, budget: u32, actions: &[HiddenAction]) {
        let mut real = HiddenMechanicsGame::new(effect, budget).expect("valid production world");
        let mut reference = ReferenceWorld::new(effect, budget).expect("valid reference world");
        assert_eq!(real.observe(), reference.observe());
        assert!(state_matches(real.state(), reference.state()));
        assert_eq!(real.status(), reference.status());
        for action in actions {
            match (real.step(*action), reference.step(*action)) {
                (Ok(actual), Ok(expected)) => {
                    assert!(transition_matches(actual, expected));
                    assert_eq!(real.observe(), expected.observation);
                }
                (
                    Err(HiddenMechanicsError::AlreadyTerminal(a)),
                    Err(ReferenceError::AlreadyTerminal(b)),
                ) => assert_eq!(a, b),
                (actual, expected) => panic!(
                    "F6 mismatch: {effect:?}, budget {budget}, action {action:?}: \
                     {actual:?} vs {expected:?}"
                ),
            }
        }
    }

    fn enumerate(
        effect: SwitchEffect,
        budget: u32,
        target_len: usize,
        prefix: &mut Vec<HiddenAction>,
        count: &mut u64,
    ) {
        if prefix.len() == target_len {
            compare(effect, budget, prefix);
            *count += 1;
            return;
        }
        for action in ACTIONS {
            prefix.push(action);
            enumerate(effect, budget, target_len, prefix, count);
            prefix.pop();
        }
    }

    #[test]
    fn exhaustive_differential_all_action_sequences_budgets_three_to_five() {
        let mut count = 0;
        for effect in EFFECTS {
            for budget in 3..=5 {
                enumerate(
                    effect,
                    budget,
                    usize::try_from(budget + 1).expect("small budget"),
                    &mut Vec::new(),
                    &mut count,
                );
            }
        }
        assert_eq!(count, 58_125);
    }

    #[test]
    fn goal_success_precedes_action_limit_on_the_same_step() {
        let mut real = HiddenMechanicsGame::new(SwitchEffect::OpenEastGate, 3).expect("world");
        let mut reference = ReferenceWorld::new(SwitchEffect::OpenEastGate, 3).expect("world");
        for action in [
            HiddenAction::UseSwitch,
            HiddenAction::Move(Action::East),
            HiddenAction::Move(Action::North),
        ] {
            let actual = real.step(action).expect("production step");
            let expected = reference.step(action).expect("reference step");
            assert!(transition_matches(actual, expected));
        }
        assert_eq!(real.status(), TerminalStatus::Success);
    }

    #[test]
    fn reference_rejects_zero_budget_and_differential_mutations() {
        assert_eq!(
            ReferenceWorld::new(SwitchEffect::OpenNorthGate, 0),
            Err(ReferenceError::ZeroActionLimit)
        );
        assert_eq!(
            HiddenMechanicsGame::new(SwitchEffect::OpenNorthGate, 0).err(),
            Some(HiddenMechanicsError::ZeroActionLimit)
        );
        let mut production =
            HiddenMechanicsGame::new(SwitchEffect::OpenNorthGate, 5).expect("production world");
        let mut reference =
            ReferenceWorld::new(SwitchEffect::OpenNorthGate, 5).expect("reference world");
        let actual = production
            .step(HiddenAction::UseSwitch)
            .expect("production switch");
        let expected = reference
            .step(HiddenAction::UseSwitch)
            .expect("reference switch");
        assert!(transition_matches(actual, expected));

        let mut wrong_gate = actual;
        wrong_gate.state.north_gate_open = false;
        wrong_gate.state.east_gate_open = true;
        assert!(!transition_matches(wrong_gate, expected));

        let mut wrong_cost = actual;
        wrong_cost.state.elapsed_actions += 1;
        assert!(!transition_matches(wrong_cost, expected));

        let mut wrong_flag = actual;
        wrong_flag.rule_intervened = false;
        assert!(!transition_matches(wrong_flag, expected));

        let mut wrong_observation = actual;
        wrong_observation.observation.switch_available = true;
        assert!(!transition_matches(wrong_observation, expected));

        let mut wrong_terminal = actual;
        wrong_terminal.status = TerminalStatus::ActionLimit;
        assert!(!transition_matches(wrong_terminal, expected));
    }
}
