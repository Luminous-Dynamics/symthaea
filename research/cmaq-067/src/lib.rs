#![forbid(unsafe_code)]

//! Structural composition of C065 acquisition decisions and C064 compute
//! allocations. This crate validates receipt identity and ordering only.
//! It does not schedule observations, calculate e-factors, authenticate
//! external evidence, or establish the statistical null.

use std::collections::HashSet;

use sha2::{Digest, Sha256};

pub const WEIGHT_SCALE_PPM: u32 = 1_000_000;
pub const MAX_ACTIONS: usize = 16;
pub const MAX_IDENTIFIER_BYTES: usize = 256;
const JOINT_DOMAIN: &[u8] = b"LUMINOUS-DYNAMICS/CMAQ-067/JOINT-RECEIPT/V1\0";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuaranteeClass {
    AnytimeTypeI,
    AnytimeFwer,
    FixedHorizonTypeI,
    Fdr,
    SupFdr,
    Eop,
    Arl0Qcd,
}

impl GuaranteeClass {
    fn as_str(self) -> &'static str {
        match self {
            Self::AnytimeTypeI => "anytime_type_i",
            Self::AnytimeFwer => "anytime_fwer",
            Self::FixedHorizonTypeI => "fixed_horizon_type_i",
            Self::Fdr => "fdr",
            Self::SupFdr => "sup_fdr",
            Self::Eop => "eop",
            Self::Arl0Qcd => "arl0_qcd",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScopeIdentity {
    pub experiment_id: String,
    pub stream_id: String,
    pub observation_id: String,
    pub sequence: u64,
    pub source_stream_sha256: String,
    pub pre_pair_context_sha256: String,
    pub null_contract_sha256: String,
    pub filtration_contract_sha256: String,
    pub guarantee_class: GuaranteeClass,
}

impl ScopeIdentity {
    fn validate(&self) -> Result<(), ComposeError> {
        validate_identifier(&self.experiment_id)?;
        validate_identifier(&self.stream_id)?;
        validate_identifier(&self.observation_id)?;
        if self.sequence == 0 {
            return Err(ComposeError::InvalidSequence);
        }
        validate_digest(&self.source_stream_sha256)?;
        validate_digest(&self.pre_pair_context_sha256)?;
        validate_digest(&self.null_contract_sha256)?;
        validate_digest(&self.filtration_contract_sha256)?;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcquisitionDisposition {
    Selected,
    NotSelected,
    Unavailable,
    UnknownOutcome,
    OutcomeDependent,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AcquisitionReceipt {
    pub scope: ScopeIdentity,
    pub disposition: AcquisitionDisposition,
    pub decision_epoch: u64,
    /// Epoch at which pre-pair context Z_t is available to the compute policy.
    pub context_available_epoch: Option<u64>,
    /// Epoch at which the current X_t/Y_t pair becomes available to the monitor.
    pub response_pair_available_epoch: Option<u64>,
    /// Probability, in millionths, of selecting this stream under the frozen policy.
    pub selection_probability_ppm: u32,
    pub acquisition_cost_units: u64,
    pub acquisition_budget_units: u64,
    pub policy_sha256: String,
    pub randomness_receipt_sha256: String,
    pub selection_trace_sha256: String,
}

impl AcquisitionReceipt {
    fn validate(&self) -> Result<(), ComposeError> {
        self.scope.validate()?;
        validate_digest(&self.policy_sha256)?;
        validate_digest(&self.randomness_receipt_sha256)?;
        validate_digest(&self.selection_trace_sha256)?;
        if self.decision_epoch == 0 {
            return Err(ComposeError::InvalidEventEpoch);
        }
        if self.selection_probability_ppm > WEIGHT_SCALE_PPM {
            return Err(ComposeError::InvalidSelectionProbability);
        }
        if self.acquisition_budget_units == 0
            || self.acquisition_cost_units > self.acquisition_budget_units
        {
            return Err(ComposeError::AcquisitionBudgetExceeded);
        }

        match self.disposition {
            AcquisitionDisposition::Selected => {
                if self.selection_probability_ppm == 0 {
                    return Err(ComposeError::InvalidSelectionProbability);
                }
                let context_epoch = self
                    .context_available_epoch
                    .ok_or(ComposeError::MissingContextAvailability)?;
                let pair_epoch = self
                    .response_pair_available_epoch
                    .ok_or(ComposeError::MissingPairAvailability)?;
                if context_epoch == 0 || pair_epoch == 0 {
                    return Err(ComposeError::InvalidEventEpoch);
                }
                if context_epoch >= pair_epoch {
                    return Err(ComposeError::ContextNotBeforeResponse);
                }
                if self.decision_epoch >= pair_epoch {
                    return Err(ComposeError::AcquisitionAfterResponse);
                }
            }
            AcquisitionDisposition::NotSelected | AcquisitionDisposition::Unavailable => {
                if self.context_available_epoch.is_some()
                    || self.response_pair_available_epoch.is_some()
                {
                    return Err(ComposeError::UnexpectedAvailabilityForSkip);
                }
            }
            AcquisitionDisposition::UnknownOutcome
            | AcquisitionDisposition::OutcomeDependent => {}
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActionWeight {
    pub action_id: String,
    /// Integer probability mass. All evaluated actions must sum to 1_000_000.
    pub weight_ppm: u32,
    /// Declared upper-bound cost units for this action on this observation.
    pub cost_units: u64,
    /// Digest of the action's independently reviewed conditional-factor contract.
    pub factor_contract_sha256: String,
    pub representation_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputeAllocationReceipt {
    pub scope: ScopeIdentity,
    pub decision_epoch: u64,
    pub action_budget: u16,
    pub compute_budget_units: u64,
    pub actions: Vec<ActionWeight>,
    pub policy_sha256: String,
    pub randomness_receipt_sha256: String,
    pub action_catalog_sha256: String,
    pub cost_profile_sha256: String,
    pub allocation_trace_sha256: String,
}

impl ComputeAllocationReceipt {
    fn validate(&self) -> Result<(), ComposeError> {
        self.scope.validate()?;
        validate_digest(&self.policy_sha256)?;
        validate_digest(&self.randomness_receipt_sha256)?;
        validate_digest(&self.action_catalog_sha256)?;
        validate_digest(&self.cost_profile_sha256)?;
        validate_digest(&self.allocation_trace_sha256)?;

        if self.decision_epoch == 0 {
            return Err(ComposeError::InvalidEventEpoch);
        }
        if self.action_budget == 0
            || usize::from(self.action_budget) > MAX_ACTIONS
            || self.actions.is_empty()
            || self.actions.len() > usize::from(self.action_budget)
        {
            return Err(ComposeError::InvalidActionBudget);
        }
        if self.compute_budget_units == 0 {
            return Err(ComposeError::InvalidComputeBudget);
        }

        let mut ids = HashSet::with_capacity(self.actions.len());
        let mut weight_sum = 0_u64;
        let mut cost_sum = 0_u64;
        for action in &self.actions {
            validate_identifier(&action.action_id)?;
            validate_digest(&action.factor_contract_sha256)?;
            validate_digest(&action.representation_sha256)?;
            if !ids.insert(action.action_id.as_str()) {
                return Err(ComposeError::DuplicateAction);
            }
            if action.weight_ppm == 0 || action.weight_ppm > WEIGHT_SCALE_PPM {
                return Err(ComposeError::InvalidActionWeight);
            }
            weight_sum = weight_sum
                .checked_add(u64::from(action.weight_ppm))
                .ok_or(ComposeError::WeightSumOverflow)?;
            if action.cost_units == 0 {
                return Err(ComposeError::InvalidActionCost);
            }
            cost_sum = cost_sum
                .checked_add(action.cost_units)
                .ok_or(ComposeError::ActionCostOverflow)?;
        }
        if weight_sum != u64::from(WEIGHT_SCALE_PPM) {
            return Err(ComposeError::WeightsNotNormalized);
        }
        if cost_sum > self.compute_budget_units {
            return Err(ComposeError::ComputeBudgetExceeded);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoUpdateReason {
    NotSelected,
    Unavailable,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JointPermit {
    Evaluate {
        scope: ScopeIdentity,
        actions: Vec<ActionWeight>,
        action_budget: u16,
        compute_budget_units: u64,
        acquisition_trace_sha256: String,
        compute_trace_sha256: String,
        joint_receipt_sha256: String,
    },
    NoUpdate {
        scope: ScopeIdentity,
        reason: NoUpdateReason,
        acquisition_trace_sha256: String,
        joint_receipt_sha256: String,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComposeError {
    InvalidIdentifier,
    InvalidDigest,
    InvalidSequence,
    InvalidEventEpoch,
    InvalidSelectionProbability,
    AcquisitionBudgetExceeded,
    MissingContextAvailability,
    MissingPairAvailability,
    ContextNotBeforeResponse,
    AcquisitionAfterResponse,
    UnexpectedAvailabilityForSkip,
    MissingComputeReceipt,
    UnexpectedComputeReceipt,
    UnknownAcquisitionOutcome,
    OutcomeDependentAcquisition,
    ScopeMismatch,
    ComputeDecisionOutOfOrder,
    ComputeDecisionAfterResponse,
    InvalidActionBudget,
    InvalidComputeBudget,
    DuplicateAction,
    InvalidActionWeight,
    WeightsNotNormalized,
    WeightSumOverflow,
    InvalidActionCost,
    ActionCostOverflow,
    ComputeBudgetExceeded,
}

impl std::fmt::Display for ComposeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ComposeError {}

/// Compose two independently issued receipts into one pre-observation permit.
///
/// The receipts must identify the same stream, observation, sequence, source,
/// pre-pair context, null contract, filtration contract and guarantee class.
/// Epoch values are externally supplied evidence; this function checks their
/// ordering but cannot authenticate the clock or the event log.
pub fn compose_receipts(
    acquisition: &AcquisitionReceipt,
    compute: Option<&ComputeAllocationReceipt>,
) -> Result<JointPermit, ComposeError> {
    acquisition.validate()?;

    match acquisition.disposition {
        AcquisitionDisposition::NotSelected => {
            if compute.is_some() {
                return Err(ComposeError::UnexpectedComputeReceipt);
            }
            let digest = joint_digest(acquisition, None);
            Ok(JointPermit::NoUpdate {
                scope: acquisition.scope.clone(),
                reason: NoUpdateReason::NotSelected,
                acquisition_trace_sha256: acquisition.selection_trace_sha256.clone(),
                joint_receipt_sha256: digest,
            })
        }
        AcquisitionDisposition::Unavailable => {
            if compute.is_some() {
                return Err(ComposeError::UnexpectedComputeReceipt);
            }
            let digest = joint_digest(acquisition, None);
            Ok(JointPermit::NoUpdate {
                scope: acquisition.scope.clone(),
                reason: NoUpdateReason::Unavailable,
                acquisition_trace_sha256: acquisition.selection_trace_sha256.clone(),
                joint_receipt_sha256: digest,
            })
        }
        AcquisitionDisposition::UnknownOutcome => {
            Err(ComposeError::UnknownAcquisitionOutcome)
        }
        AcquisitionDisposition::OutcomeDependent => {
            Err(ComposeError::OutcomeDependentAcquisition)
        }
        AcquisitionDisposition::Selected => {
            let compute = compute.ok_or(ComposeError::MissingComputeReceipt)?;
            compute.validate()?;
            if acquisition.scope != compute.scope {
                return Err(ComposeError::ScopeMismatch);
            }

            let context_epoch = acquisition
                .context_available_epoch
                .ok_or(ComposeError::MissingContextAvailability)?;
            let pair_epoch = acquisition
                .response_pair_available_epoch
                .ok_or(ComposeError::MissingPairAvailability)?;

            // The selected stream is fixed first; its pre-pair context must
            // exist before the compute policy freezes the action subset; all
            // selected factors must be fixed before the current pair arrives.
            if acquisition.decision_epoch >= compute.decision_epoch
                || context_epoch >= compute.decision_epoch
            {
                return Err(ComposeError::ComputeDecisionOutOfOrder);
            }
            if compute.decision_epoch >= pair_epoch {
                return Err(ComposeError::ComputeDecisionAfterResponse);
            }

            let digest = joint_digest(acquisition, Some(compute));
            Ok(JointPermit::Evaluate {
                scope: acquisition.scope.clone(),
                actions: compute.actions.clone(),
                action_budget: compute.action_budget,
                compute_budget_units: compute.compute_budget_units,
                acquisition_trace_sha256: acquisition.selection_trace_sha256.clone(),
                compute_trace_sha256: compute.allocation_trace_sha256.clone(),
                joint_receipt_sha256: digest,
            })
        }
    }
}

fn validate_identifier(value: &str) -> Result<(), ComposeError> {
    if value.trim().is_empty() || value.len() > MAX_IDENTIFIER_BYTES {
        return Err(ComposeError::InvalidIdentifier);
    }
    Ok(())
}

fn validate_digest(value: &str) -> Result<(), ComposeError> {
    if value.len() != 64
        || !value
            .as_bytes()
            .iter()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
    {
        return Err(ComposeError::InvalidDigest);
    }
    Ok(())
}

fn hash_field(hasher: &mut Sha256, value: &[u8]) {
    hasher.update((value.len() as u64).to_le_bytes());
    hasher.update(value);
}

fn hash_u64(hasher: &mut Sha256, value: u64) {
    hasher.update(value.to_le_bytes());
}

fn hash_scope(hasher: &mut Sha256, scope: &ScopeIdentity) {
    hash_field(hasher, scope.experiment_id.as_bytes());
    hash_field(hasher, scope.stream_id.as_bytes());
    hash_field(hasher, scope.observation_id.as_bytes());
    hash_u64(hasher, scope.sequence);
    hash_field(hasher, scope.source_stream_sha256.as_bytes());
    hash_field(hasher, scope.pre_pair_context_sha256.as_bytes());
    hash_field(hasher, scope.null_contract_sha256.as_bytes());
    hash_field(hasher, scope.filtration_contract_sha256.as_bytes());
    hash_field(hasher, scope.guarantee_class.as_str().as_bytes());
}

fn joint_digest(
    acquisition: &AcquisitionReceipt,
    compute: Option<&ComputeAllocationReceipt>,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(JOINT_DOMAIN);
    hash_scope(&mut hasher, &acquisition.scope);
    hash_field(
        &mut hasher,
        match acquisition.disposition {
            AcquisitionDisposition::Selected => b"selected",
            AcquisitionDisposition::NotSelected => b"not_selected",
            AcquisitionDisposition::Unavailable => b"unavailable",
            AcquisitionDisposition::UnknownOutcome => b"unknown_outcome",
            AcquisitionDisposition::OutcomeDependent => b"outcome_dependent",
        },
    );
    hash_u64(&mut hasher, acquisition.decision_epoch);
    hash_u64(
        &mut hasher,
        u64::from(acquisition.selection_probability_ppm),
    );
    hash_u64(&mut hasher, acquisition.acquisition_cost_units);
    hash_u64(&mut hasher, acquisition.acquisition_budget_units);
    hash_field(&mut hasher, acquisition.policy_sha256.as_bytes());
    hash_field(
        &mut hasher,
        acquisition.randomness_receipt_sha256.as_bytes(),
    );
    hash_field(&mut hasher, acquisition.selection_trace_sha256.as_bytes());
    if let Some(epoch) = acquisition.context_available_epoch {
        hash_u64(&mut hasher, epoch);
    } else {
        hash_u64(&mut hasher, 0);
    }
    if let Some(epoch) = acquisition.response_pair_available_epoch {
        hash_u64(&mut hasher, epoch);
    } else {
        hash_u64(&mut hasher, 0);
    }

    if let Some(compute) = compute {
        hash_field(&mut hasher, b"compute_present");
        hash_scope(&mut hasher, &compute.scope);
        hash_u64(&mut hasher, compute.decision_epoch);
        hash_u64(&mut hasher, u64::from(compute.action_budget));
        hash_u64(&mut hasher, compute.compute_budget_units);
        hash_field(&mut hasher, compute.policy_sha256.as_bytes());
        hash_field(
            &mut hasher,
            compute.randomness_receipt_sha256.as_bytes(),
        );
        hash_field(&mut hasher, compute.action_catalog_sha256.as_bytes());
        hash_field(&mut hasher, compute.cost_profile_sha256.as_bytes());
        hash_field(&mut hasher, compute.allocation_trace_sha256.as_bytes());
        hash_u64(&mut hasher, compute.actions.len() as u64);
        for action in &compute.actions {
            hash_field(&mut hasher, action.action_id.as_bytes());
            hash_u64(&mut hasher, u64::from(action.weight_ppm));
            hash_u64(&mut hasher, action.cost_units);
            hash_field(&mut hasher, action.factor_contract_sha256.as_bytes());
            hash_field(&mut hasher, action.representation_sha256.as_bytes());
        }
    } else {
        hash_field(&mut hasher, b"compute_absent");
    }

    let bytes = hasher.finalize();
    let mut output = String::with_capacity(64);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for byte in bytes {
        output.push(char::from(HEX[usize::from(byte >> 4)]));
        output.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digest(n: u64) -> String {
        format!("{n:064x}")
    }

    fn scope() -> ScopeIdentity {
        ScopeIdentity {
            experiment_id: "cmaq-067-test".to_owned(),
            stream_id: "stream-7".to_owned(),
            observation_id: "pair-19".to_owned(),
            sequence: 19,
            source_stream_sha256: digest(1),
            pre_pair_context_sha256: digest(2),
            null_contract_sha256: digest(3),
            filtration_contract_sha256: digest(4),
            guarantee_class: GuaranteeClass::AnytimeTypeI,
        }
    }

    fn acquisition() -> AcquisitionReceipt {
        AcquisitionReceipt {
            scope: scope(),
            disposition: AcquisitionDisposition::Selected,
            decision_epoch: 100,
            context_available_epoch: Some(105),
            response_pair_available_epoch: Some(120),
            selection_probability_ppm: 250_000,
            acquisition_cost_units: 10,
            acquisition_budget_units: 20,
            policy_sha256: digest(5),
            randomness_receipt_sha256: digest(6),
            selection_trace_sha256: digest(7),
        }
    }

    fn action(id: &str, weight_ppm: u32, cost_units: u64, n: u64) -> ActionWeight {
        ActionWeight {
            action_id: id.to_owned(),
            weight_ppm,
            cost_units,
            factor_contract_sha256: digest(n),
            representation_sha256: digest(n + 100),
        }
    }

    fn compute() -> ComputeAllocationReceipt {
        ComputeAllocationReceipt {
            scope: scope(),
            decision_epoch: 110,
            action_budget: 4,
            compute_budget_units: 30,
            actions: vec![
                action("global-low-cost", 600_000, 10, 8),
                action("rare-context", 400_000, 15, 9),
            ],
            policy_sha256: digest(10),
            randomness_receipt_sha256: digest(11),
            action_catalog_sha256: digest(12),
            cost_profile_sha256: digest(13),
            allocation_trace_sha256: digest(14),
        }
    }

    #[test]
    fn composes_matching_pre_response_receipts() {
        let permit = compose_receipts(&acquisition(), Some(&compute())).unwrap();
        match permit {
            JointPermit::Evaluate {
                actions,
                joint_receipt_sha256,
                ..
            } => {
                assert_eq!(actions.len(), 2);
                assert_eq!(actions.iter().map(|a| a.weight_ppm).sum::<u32>(), WEIGHT_SCALE_PPM);
                assert_eq!(joint_receipt_sha256.len(), 64);
            }
            JointPermit::NoUpdate { .. } => panic!("selected observation must produce evaluate permit"),
        }
    }

    #[test]
    fn digest_is_deterministic_and_content_sensitive() {
        let a = compose_receipts(&acquisition(), Some(&compute())).unwrap();
        let b = compose_receipts(&acquisition(), Some(&compute())).unwrap();
        assert_eq!(a, b);

        let mut changed = compute();
        changed.actions[0].weight_ppm = 500_000;
        changed.actions[1].weight_ppm = 500_000;
        let c = compose_receipts(&acquisition(), Some(&changed)).unwrap();
        assert_ne!(a, c);
    }

    #[test]
    fn previsible_skip_yields_neutral_no_update() {
        let mut skipped = acquisition();
        skipped.disposition = AcquisitionDisposition::NotSelected;
        skipped.context_available_epoch = None;
        skipped.response_pair_available_epoch = None;
        let permit = compose_receipts(&skipped, None).unwrap();
        assert!(matches!(
            permit,
            JointPermit::NoUpdate {
                reason: NoUpdateReason::NotSelected,
                ..
            }
        ));
    }

    #[test]
    fn previsible_unavailability_yields_neutral_no_update() {
        let mut unavailable = acquisition();
        unavailable.disposition = AcquisitionDisposition::Unavailable;
        unavailable.context_available_epoch = None;
        unavailable.response_pair_available_epoch = None;
        let permit = compose_receipts(&unavailable, None).unwrap();
        assert!(matches!(
            permit,
            JointPermit::NoUpdate {
                reason: NoUpdateReason::Unavailable,
                ..
            }
        ));
    }

    #[test]
    fn skip_cannot_smuggle_compute_receipt() {
        let mut skipped = acquisition();
        skipped.disposition = AcquisitionDisposition::NotSelected;
        skipped.context_available_epoch = None;
        skipped.response_pair_available_epoch = None;
        assert_eq!(
            compose_receipts(&skipped, Some(&compute())),
            Err(ComposeError::UnexpectedComputeReceipt)
        );
    }

    #[test]
    fn unknown_outcome_fails_closed() {
        let mut unknown = acquisition();
        unknown.disposition = AcquisitionDisposition::UnknownOutcome;
        assert_eq!(
            compose_receipts(&unknown, None),
            Err(ComposeError::UnknownAcquisitionOutcome)
        );
    }

    #[test]
    fn outcome_dependent_acquisition_is_rejected() {
        let mut leaked = acquisition();
        leaked.disposition = AcquisitionDisposition::OutcomeDependent;
        assert_eq!(
            compose_receipts(&leaked, None),
            Err(ComposeError::OutcomeDependentAcquisition)
        );
    }

    #[test]
    fn selected_acquisition_requires_compute_receipt() {
        assert_eq!(
            compose_receipts(&acquisition(), None),
            Err(ComposeError::MissingComputeReceipt)
        );
    }

    #[test]
    fn acquisition_and_compute_must_bind_same_scope() {
        let mut selected_compute = compute();
        selected_compute.scope.observation_id = "another-pair".to_owned();
        assert_eq!(
            compose_receipts(&acquisition(), Some(&selected_compute)),
            Err(ComposeError::ScopeMismatch)
        );
    }

    #[test]
    fn different_null_contracts_or_guarantee_classes_cannot_mix() {
        let mut selected_compute = compute();
        selected_compute.scope.null_contract_sha256 = digest(99);
        assert_eq!(
            compose_receipts(&acquisition(), Some(&selected_compute)),
            Err(ComposeError::ScopeMismatch)
        );

        let mut selected_compute = compute();
        selected_compute.scope.guarantee_class = GuaranteeClass::AnytimeFwer;
        assert_eq!(
            compose_receipts(&acquisition(), Some(&selected_compute)),
            Err(ComposeError::ScopeMismatch)
        );
    }

    #[test]
    fn compute_cannot_follow_current_response_arrival() {
        let mut selected_compute = compute();
        selected_compute.decision_epoch = 120;
        assert_eq!(
            compose_receipts(&acquisition(), Some(&selected_compute)),
            Err(ComposeError::ComputeDecisionAfterResponse)
        );
    }

    #[test]
    fn compute_cannot_use_context_that_has_not_arrived() {
        let mut selected_compute = compute();
        selected_compute.decision_epoch = 104;
        assert_eq!(
            compose_receipts(&acquisition(), Some(&selected_compute)),
            Err(ComposeError::ComputeDecisionOutOfOrder)
        );
    }

    #[test]
    fn compute_cannot_precede_acquisition_decision() {
        let mut selected_compute = compute();
        selected_compute.decision_epoch = 99;
        assert_eq!(
            compose_receipts(&acquisition(), Some(&selected_compute)),
            Err(ComposeError::ComputeDecisionOutOfOrder)
        );
    }

    #[test]
    fn action_weights_must_sum_exactly_to_one() {
        let mut selected_compute = compute();
        selected_compute.actions[0].weight_ppm = 599_999;
        assert_eq!(
            compose_receipts(&acquisition(), Some(&selected_compute)),
            Err(ComposeError::WeightsNotNormalized)
        );
    }

    #[test]
    fn zero_weight_action_is_rejected() {
        let mut selected_compute = compute();
        selected_compute.actions[0].weight_ppm = 0;
        selected_compute.actions[1].weight_ppm = WEIGHT_SCALE_PPM;
        assert_eq!(
            compose_receipts(&acquisition(), Some(&selected_compute)),
            Err(ComposeError::InvalidActionWeight)
        );
    }

    #[test]
    fn duplicate_action_is_rejected() {
        let mut selected_compute = compute();
        selected_compute.actions[1].action_id = selected_compute.actions[0].action_id.clone();
        assert_eq!(
            compose_receipts(&acquisition(), Some(&selected_compute)),
            Err(ComposeError::DuplicateAction)
        );
    }

    #[test]
    fn action_and_cost_budgets_are_enforced() {
        let mut selected_compute = compute();
        selected_compute.compute_budget_units = 24;
        assert_eq!(
            compose_receipts(&acquisition(), Some(&selected_compute)),
            Err(ComposeError::ComputeBudgetExceeded)
        );

        let mut selected_compute = compute();
        selected_compute.action_budget = 1;
        assert_eq!(
            compose_receipts(&acquisition(), Some(&selected_compute)),
            Err(ComposeError::InvalidActionBudget)
        );
    }

    #[test]
    fn malformed_receipt_digest_is_rejected() {
        let mut selected = acquisition();
        selected.selection_trace_sha256 = "not-a-sha256".to_owned();
        assert_eq!(
            compose_receipts(&selected, Some(&compute())),
            Err(ComposeError::InvalidDigest)
        );
    }

    #[test]
    fn missing_pre_pair_context_is_rejected() {
        let mut selected = acquisition();
        selected.context_available_epoch = None;
        assert_eq!(
            compose_receipts(&selected, Some(&compute())),
            Err(ComposeError::MissingContextAvailability)
        );
    }

    #[test]
    fn invalid_context_response_order_is_rejected() {
        let mut selected = acquisition();
        selected.context_available_epoch = Some(120);
        assert_eq!(
            compose_receipts(&selected, Some(&compute())),
            Err(ComposeError::ContextNotBeforeResponse)
        );
    }
}
