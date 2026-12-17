// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Bounded Minsky-style unit financing-regime classification.
//!
//! This module compares one borrower's same-period cash flow with interest and
//! principal commitments. It is deliberately not a fraud detector, sovereign
//! debt-sustainability model, financial-institution liquidity model, systemic
//! classifier, or policy authority.
//!
//! The classification is a candidate disposition under an explicit profile.
//! Missing financing-source evidence produces an indeterminate result rather
//! than a forced label. Amounts use integer minor currency units; the caller
//! must ensure that every amount refers to the same currency and period.

use crate::error::{EconomicsError, Result};

/// Exact profile identifier implemented by this first bounded kernel.
pub const MINSKY_UNIT_CASHFLOW_PROFILE_V1: &str = "MINSKY_UNIT_CASHFLOW_V1";

/// Cash-flow construction profile for non-financial firms. Includes cash
/// operating receipts less operating costs, cash taxes, working-capital
/// investment and maintenance capex; excludes interest, principal, new
/// borrowing, asset sales and financial revaluations.
pub const FIRM_CFADS_MEASUREMENT_PROFILE_V1: &str =
    "FIRM_CFADS_AFTER_OPEX_TAX_WC_MAINTENANCE_V1";

/// Cash-flow construction profile for households. Includes recurring
/// after-tax disposable resources less essential non-debt expenditure;
/// excludes debt service, new borrowing, asset sales and asset revaluations.
pub const HOUSEHOLD_DISPOSABLE_MEASUREMENT_PROFILE_V1: &str =
    "HOUSEHOLD_DISPOSABLE_AFTER_ESSENTIAL_NONDEBT_V1";

/// Subject whose debt-service cash flow is being evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinancingSubjectKind {
    /// Non-financial firm evaluated using operating cash flow available for debt service.
    NonFinancialFirm,
    /// Household evaluated using disposable cash flow after essential expenditure.
    Household,
    /// Deliberately unsupported until a separate liquidity/funding profile exists.
    FinancialInstitution,
    /// Deliberately unsupported until a sovereign-specific profile handles
    /// currency sovereignty, tax capacity, monetary operations and FX exposure.
    Sovereign,
    /// Aggregates are not classified by averaging unit-level Minsky labels.
    Sector,
    /// Whole-country classification is outside this unit-level kernel.
    CountrySystem,
    /// Cross-border networks require a separate network/contagion profile.
    CrossBorderNetwork,
    /// Global aggregates are not a valid subject for this unit-level profile.
    GlobalAggregate,
}

/// Named meaning of the cash-flow coordinate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CashFlowBasis {
    /// Operating cash flow available for debt service, after operating costs
    /// and tax, but before interest and principal.
    OperatingCashFlow,
    /// Household disposable cash flow after essential non-debt expenditure,
    /// but before the evaluated debt's interest and principal.
    DisposableCashFlowAfterEssentials,
    /// Reserved for a future explicitly specified sovereign profile.
    PrimaryFiscalCashFlow,
    /// Reserved for a future financial-institution funding/liquidity profile.
    FinancialIntermediationCashFlow,
    /// Reserved; aggregates need a separately specified aggregation theorem.
    AggregateNetCashFlow,
}

/// Candidate disposition under the named Minsky-style unit cash-flow profile.
///
/// `MixedRegime` is reserved for an explicit aggregation layer. This unit
/// classifier never infers it by pooling unlike subjects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinancingRegimeDisposition {
    HedgeFinanceCandidate,
    SpeculativeFinanceCandidate,
    PonziFinanceCandidate,
    /// A known debt-service gap exists, but the required financing mechanism
    /// is not evidenced as a rollover/support dependence.
    CashFlowDebtServiceGap,
    NoDebtServiceExposure,
    Indeterminate,
    UnsupportedProfile,
    MixedRegime,
}

/// Coordinates whose absence blocks the corresponding candidate disposition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MissingFinancingCoordinate {
    AvailableCashFlow,
    InterestDue,
    PrincipalDue,
    PrincipalRefinanced,
    NewBorrowingUsedForInterest,
    AssetRealizationUsedForInterest,
    InterestCapitalized,
}

/// Independently identified non-operating sources used to meet or defer
/// interest. Each `Some(0)` means the source was observed and absent; `None`
/// means the source was not observed/qualified.
///
/// The three amounts must be non-overlapping uses. For example, the same
/// proceeds must not be counted as both new borrowing and asset realization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct InterestSupportEvidence {
    pub new_borrowing_used_for_interest_minor: Option<i128>,
    pub asset_realization_used_for_interest_minor: Option<i128>,
    pub interest_capitalized_minor: Option<i128>,
}

/// One subject's financial position over one explicit observation period.
///
/// All monetary amounts are integer minor units in `currency_code`. The cash
/// flow, interest, principal and funding coordinates must share the same
/// period, currency, consolidation perimeter and evidence frontier. Upstream
/// source receipts and provenance remain the responsibility of Mycelix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FinancingRegimeObservation {
    pub classification_profile_id: String,
    pub subject_ref: String,
    /// Versioned upstream definition of cash-flow construction (included and
    /// excluded flows); the classifier does not infer this methodology.
    pub cash_flow_measurement_profile_id: String,
    pub subject_kind: FinancingSubjectKind,
    pub cash_flow_basis: CashFlowBasis,
    pub currency_code: String,
    pub minor_unit_exponent: u8,
    pub period_id: String,
    /// Context only. Debt stock is intentionally not used to assign the regime.
    pub debt_stock_minor: Option<i128>,
    /// Signed internal cash flow available before this period's interest/principal.
    pub available_cash_flow_minor: Option<i128>,
    pub interest_due_minor: Option<i128>,
    pub principal_due_minor: Option<i128>,
    /// Principal obligations actually refinanced/rolled over in this period.
    pub principal_refinanced_minor: Option<i128>,
    pub interest_support: InterestSupportEvidence,
}

/// Auditable result with the amounts and evidence gaps retained.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FinancingRegimeResult {
    pub classification_profile_id: String,
    pub subject_ref: String,
    /// Versioned upstream definition of cash-flow construction (included and
    /// excluded flows); the classifier does not infer this methodology.
    pub cash_flow_measurement_profile_id: String,
    pub subject_kind: FinancingSubjectKind,
    pub cash_flow_basis: CashFlowBasis,
    pub currency_code: String,
    pub minor_unit_exponent: u8,
    pub period_id: String,
    pub disposition: FinancingRegimeDisposition,
    pub debt_stock_minor: Option<i128>,
    pub available_cash_flow_minor: Option<i128>,
    pub interest_due_minor: Option<i128>,
    pub principal_due_minor: Option<i128>,
    pub principal_refinanced_minor: Option<i128>,
    pub non_operating_interest_support_known_minor: i128,
    pub interest_support_complete: bool,
    pub cash_after_interest_minor: Option<i128>,
    pub cash_after_interest_and_principal_minor: Option<i128>,
    pub interest_shortfall_minor: Option<i128>,
    pub principal_shortfall_after_cash_flow_minor: Option<i128>,
    /// Residual principal gap after subtracting the evidenced rollover amount.
    pub principal_shortfall_after_rollover_minor: Option<i128>,
    /// Residual interest gap only when all three non-operating support channels
    /// are observed; otherwise None because total support is incomplete.
    pub interest_shortfall_after_complete_support_minor: Option<i128>,
    pub missing_coordinates: Vec<MissingFinancingCoordinate>,
}

fn supported_measurement_profile(
    subject: FinancingSubjectKind,
    basis: CashFlowBasis,
    profile_id: &str,
) -> bool {
    matches!(
        (subject, basis, profile_id),
        (
            FinancingSubjectKind::NonFinancialFirm,
            CashFlowBasis::OperatingCashFlow,
            FIRM_CFADS_MEASUREMENT_PROFILE_V1
        ) | (
            FinancingSubjectKind::Household,
            CashFlowBasis::DisposableCashFlowAfterEssentials,
            HOUSEHOLD_DISPOSABLE_MEASUREMENT_PROFILE_V1
        )
    )
}

fn validate_metadata(observation: &FinancingRegimeObservation) -> Result<()> {
    if observation.classification_profile_id.trim().is_empty()
        || observation.subject_ref.trim().is_empty()
        || observation.cash_flow_measurement_profile_id.trim().is_empty()
        || observation.period_id.trim().is_empty()
    {
        return Err(EconomicsError::InvalidParameter {
            context: "financing-regime identity fields must be non-empty",
        });
    }
    let currency = observation.currency_code.as_bytes();
    if currency.len() != 3 || !currency.iter().all(u8::is_ascii_uppercase) {
        return Err(EconomicsError::InvalidParameter {
            context: "currency_code must be a three-letter uppercase code token",
        });
    }
    if observation.minor_unit_exponent > 4 {
        return Err(EconomicsError::InvalidParameter {
            context: "minor_unit_exponent must be in the supported range 0..=4",
        });
    }
    for amount in [
        observation.debt_stock_minor,
        observation.interest_due_minor,
        observation.principal_due_minor,
        observation.principal_refinanced_minor,
        observation.interest_support.new_borrowing_used_for_interest_minor,
        observation.interest_support.asset_realization_used_for_interest_minor,
        observation.interest_support.interest_capitalized_minor,
    ]
    .into_iter()
    .flatten()
    {
        if amount < 0 {
            return Err(EconomicsError::InvalidParameter {
                context: "debt, obligation, rollover and support amounts must be non-negative",
            });
        }
    }
    if let (Some(principal_due), Some(principal_refinanced)) =
        (observation.principal_due_minor, observation.principal_refinanced_minor)
    {
        if principal_refinanced > principal_due {
            return Err(EconomicsError::InvalidParameter {
                context: "principal refinanced cannot exceed principal due",
            });
        }
    }
    if let Some(interest_due) = observation.interest_due_minor {
        let (known_interest_support, _, _) =
            support_amount_known(observation.interest_support)?;
        if known_interest_support > interest_due {
            return Err(EconomicsError::InvalidParameter {
                context: "interest support cannot exceed interest due",
            });
        }
    }
    Ok(())
}

fn missing_required(
    observation: &FinancingRegimeObservation,
) -> Vec<MissingFinancingCoordinate> {
    let mut missing = Vec::new();
    if observation.available_cash_flow_minor.is_none() {
        missing.push(MissingFinancingCoordinate::AvailableCashFlow);
    }
    if observation.interest_due_minor.is_none() {
        missing.push(MissingFinancingCoordinate::InterestDue);
    }
    if observation.principal_due_minor.is_none() {
        missing.push(MissingFinancingCoordinate::PrincipalDue);
    }
    missing
}

fn support_amount_known(
    evidence: InterestSupportEvidence,
) -> Result<(i128, bool, bool)> {
    let values = [
        evidence.new_borrowing_used_for_interest_minor,
        evidence.asset_realization_used_for_interest_minor,
        evidence.interest_capitalized_minor,
    ];
    let mut total = 0_i128;
    let mut complete = true;
    let mut any_positive = false;
    for value in values {
        match value {
            Some(amount) => {
                total = total.checked_add(amount).ok_or(EconomicsError::NumericalFailure {
                    context: "interest support sum overflowed i128",
                })?;
                any_positive |= amount > 0;
            }
            None => complete = false,
        }
    }
    Ok((total, complete, any_positive))
}

fn missing_support_coordinates(
    evidence: InterestSupportEvidence,
) -> Vec<MissingFinancingCoordinate> {
    let mut missing = Vec::new();
    if evidence.new_borrowing_used_for_interest_minor.is_none() {
        missing.push(MissingFinancingCoordinate::NewBorrowingUsedForInterest);
    }
    if evidence.asset_realization_used_for_interest_minor.is_none() {
        missing.push(MissingFinancingCoordinate::AssetRealizationUsedForInterest);
    }
    if evidence.interest_capitalized_minor.is_none() {
        missing.push(MissingFinancingCoordinate::InterestCapitalized);
    }
    missing
}

fn indeterminate_result(
    observation: &FinancingRegimeObservation,
    missing_coordinates: Vec<MissingFinancingCoordinate>,
) -> Result<FinancingRegimeResult> {
    let (known_support, support_complete, _) =
        support_amount_known(observation.interest_support)?;
    Ok(FinancingRegimeResult {
        classification_profile_id: observation.classification_profile_id.clone(),
        subject_ref: observation.subject_ref.clone(),
        cash_flow_measurement_profile_id: observation.cash_flow_measurement_profile_id.clone(),
        subject_kind: observation.subject_kind,
        cash_flow_basis: observation.cash_flow_basis,
        currency_code: observation.currency_code.clone(),
        minor_unit_exponent: observation.minor_unit_exponent,
        period_id: observation.period_id.clone(),
        disposition: FinancingRegimeDisposition::Indeterminate,
        debt_stock_minor: observation.debt_stock_minor,
        available_cash_flow_minor: observation.available_cash_flow_minor,
        interest_due_minor: observation.interest_due_minor,
        principal_due_minor: observation.principal_due_minor,
        principal_refinanced_minor: observation.principal_refinanced_minor,
        non_operating_interest_support_known_minor: known_support,
        interest_support_complete: support_complete,
        cash_after_interest_minor: None,
        cash_after_interest_and_principal_minor: None,
        interest_shortfall_minor: None,
        principal_shortfall_after_cash_flow_minor: None,
        principal_shortfall_after_rollover_minor: None,
        interest_shortfall_after_complete_support_minor: None,
        missing_coordinates,
    })
}

/// Classify one supported borrower under the explicitly named Minsky unit
/// cash-flow profile.
///
/// The rule is intentionally narrow:
///
/// - Hedge candidate: internal cash flow covers interest and principal due.
/// - Speculative candidate: internal cash flow covers interest, does not cover
///   principal due, and qualified rollover evidence is positive.
/// - Ponzi-finance candidate: internal cash flow does not cover interest and
///   qualified new-borrowing, asset-realization, or interest-capitalization
///   evidence is positive.
/// - Unfunded shortfall: an obligation gap is known and the corresponding
///   support/rollover sources are all explicitly observed as zero.
///
/// Unknown required coordinates return `Indeterminate`. The output is not a
/// fraud finding, insolvency determination, crisis forecast or system-level
/// classification.
pub fn classify_minsky_unit_cashflow(
    observation: &FinancingRegimeObservation,
) -> Result<FinancingRegimeResult> {
    validate_metadata(observation)?;

    if observation.classification_profile_id != MINSKY_UNIT_CASHFLOW_PROFILE_V1
        || !supported_measurement_profile(
            observation.subject_kind,
            observation.cash_flow_basis,
            &observation.cash_flow_measurement_profile_id,
        )
    {
        let mut result = indeterminate_result(observation, Vec::new())?;
        result.disposition = FinancingRegimeDisposition::UnsupportedProfile;
        return Ok(result);
    }

    let missing = missing_required(observation);
    if !missing.is_empty() {
        return indeterminate_result(observation, missing);
    }

    let cash_flow = observation.available_cash_flow_minor.expect("checked above");
    let interest = observation.interest_due_minor.expect("checked above");
    let principal = observation.principal_due_minor.expect("checked above");
    let total_due = interest.checked_add(principal).ok_or(EconomicsError::NumericalFailure {
        context: "interest plus principal due overflowed i128",
    })?;
    let cash_after_interest = cash_flow.checked_sub(interest).ok_or(
        EconomicsError::NumericalFailure {
            context: "cash flow less interest overflowed i128",
        },
    )?;
    let cash_after_total = cash_flow.checked_sub(total_due).ok_or(
        EconomicsError::NumericalFailure {
            context: "cash flow less total debt service overflowed i128",
        },
    )?;
    let interest_shortfall = if cash_flow < interest {
        interest.checked_sub(cash_flow).ok_or(EconomicsError::NumericalFailure {
            context: "interest shortfall overflowed i128",
        })?
    } else {
        0
    };
    let cash_after_interest_nonnegative = cash_after_interest.max(0);
    let principal_shortfall = if cash_after_interest_nonnegative < principal {
        principal.checked_sub(cash_after_interest_nonnegative).ok_or(
            EconomicsError::NumericalFailure {
                context: "principal shortfall overflowed i128",
            },
        )?
    } else {
        0
    };
    let (support_known, support_complete, support_positive) =
        support_amount_known(observation.interest_support)?;

    let (disposition, mut missing_coordinates) = if interest == 0 && principal == 0 {
        (FinancingRegimeDisposition::NoDebtServiceExposure, Vec::new())
    } else if cash_after_total >= 0 {
        (FinancingRegimeDisposition::HedgeFinanceCandidate, Vec::new())
    } else if interest == 0 || cash_after_interest >= 0 {
        match observation.principal_refinanced_minor {
            Some(refinanced) if refinanced > 0 => {
                (FinancingRegimeDisposition::SpeculativeFinanceCandidate, Vec::new())
            }
            Some(_) => (
                FinancingRegimeDisposition::CashFlowDebtServiceGap,
                Vec::new(),
            ),
            None => (
                FinancingRegimeDisposition::Indeterminate,
                vec![MissingFinancingCoordinate::PrincipalRefinanced],
            ),
        }
    } else if support_positive {
        (
            FinancingRegimeDisposition::PonziFinanceCandidate,
            missing_support_coordinates(observation.interest_support),
        )
    } else if support_complete {
        (
            FinancingRegimeDisposition::CashFlowDebtServiceGap,
            Vec::new(),
        )
    } else {
        missing_coordinates = missing_support_coordinates(observation.interest_support);
        (FinancingRegimeDisposition::Indeterminate, missing_coordinates)
    };

    Ok(FinancingRegimeResult {
        classification_profile_id: observation.classification_profile_id.clone(),
        subject_ref: observation.subject_ref.clone(),
        cash_flow_measurement_profile_id: observation.cash_flow_measurement_profile_id.clone(),
        subject_kind: observation.subject_kind,
        cash_flow_basis: observation.cash_flow_basis,
        currency_code: observation.currency_code.clone(),
        minor_unit_exponent: observation.minor_unit_exponent,
        period_id: observation.period_id.clone(),
        disposition,
        debt_stock_minor: observation.debt_stock_minor,
        available_cash_flow_minor: observation.available_cash_flow_minor,
        interest_due_minor: observation.interest_due_minor,
        principal_due_minor: observation.principal_due_minor,
        principal_refinanced_minor: observation.principal_refinanced_minor,
        non_operating_interest_support_known_minor: support_known,
        interest_support_complete: support_complete,
        cash_after_interest_minor: Some(cash_after_interest),
        cash_after_interest_and_principal_minor: Some(cash_after_total),
        interest_shortfall_minor: Some(interest_shortfall),
        principal_shortfall_after_cash_flow_minor: Some(principal_shortfall),
        principal_shortfall_after_rollover_minor: observation
            .principal_refinanced_minor
            .map(|refinanced| principal_shortfall.saturating_sub(refinanced)),
        interest_shortfall_after_complete_support_minor: support_complete
            .then(|| interest_shortfall.saturating_sub(support_known)),
        missing_coordinates,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn firm(
        cash_flow: i128,
        interest: i128,
        principal: i128,
    ) -> FinancingRegimeObservation {
        FinancingRegimeObservation {
            classification_profile_id: MINSKY_UNIT_CASHFLOW_PROFILE_V1.into(),
            subject_ref: "synthetic:firm-001".into(),
            cash_flow_measurement_profile_id: FIRM_CFADS_MEASUREMENT_PROFILE_V1.into(),
            subject_kind: FinancingSubjectKind::NonFinancialFirm,
            cash_flow_basis: CashFlowBasis::OperatingCashFlow,
            currency_code: "USD".into(),
            minor_unit_exponent: 2,
            period_id: "2026-Q1".into(),
            debt_stock_minor: Some(1_000_000),
            available_cash_flow_minor: Some(cash_flow),
            interest_due_minor: Some(interest),
            principal_due_minor: Some(principal),
            principal_refinanced_minor: Some(0),
            interest_support: InterestSupportEvidence {
                new_borrowing_used_for_interest_minor: Some(0),
                asset_realization_used_for_interest_minor: Some(0),
                interest_capitalized_minor: Some(0),
            },
        }
    }

    #[test]
    fn low_debt_hedge_financed_firm_is_hedge_candidate() {
        let result = classify_minsky_unit_cashflow(&firm(100_000, 5_000, 20_000)).unwrap();
        assert_eq!(result.disposition, FinancingRegimeDisposition::HedgeFinanceCandidate);
    }

    #[test]
    fn high_absolute_debt_with_strong_cash_flow_is_not_ponzi_finance() {
        let mut observation = firm(10_000_000, 200_000, 300_000);
        observation.debt_stock_minor = Some(900_000_000_000);
        let result = classify_minsky_unit_cashflow(&observation).unwrap();
        assert_eq!(result.disposition, FinancingRegimeDisposition::HedgeFinanceCandidate);
    }

    #[test]
    fn household_uses_its_own_declared_cash_flow_basis() {
        let mut observation = firm(100_000, 5_000, 20_000);
        observation.subject_kind = FinancingSubjectKind::Household;
        observation.cash_flow_basis = CashFlowBasis::DisposableCashFlowAfterEssentials;
        observation.cash_flow_measurement_profile_id =
            HOUSEHOLD_DISPOSABLE_MEASUREMENT_PROFILE_V1.into();
        let result = classify_minsky_unit_cashflow(&observation).unwrap();
        assert_eq!(result.disposition, FinancingRegimeDisposition::HedgeFinanceCandidate);
    }

    #[test]
    fn interest_cover_with_positive_principal_rollover_is_speculative_candidate() {
        let mut observation = firm(50_000, 20_000, 60_000);
        observation.principal_refinanced_minor = Some(30_000);
        let result = classify_minsky_unit_cashflow(&observation).unwrap();
        assert_eq!(result.disposition, FinancingRegimeDisposition::SpeculativeFinanceCandidate);
        assert_eq!(result.principal_shortfall_after_cash_flow_minor, Some(30_000));
        assert_eq!(result.principal_shortfall_after_rollover_minor, Some(0));
    }

    #[test]
    fn partial_principal_rollover_retains_the_uncovered_remainder() {
        let mut observation = firm(50_000, 20_000, 60_000);
        observation.principal_refinanced_minor = Some(10_000);
        let result = classify_minsky_unit_cashflow(&observation).unwrap();
        assert_eq!(result.disposition, FinancingRegimeDisposition::SpeculativeFinanceCandidate);
        assert_eq!(result.principal_shortfall_after_cash_flow_minor, Some(30_000));
        assert_eq!(result.principal_shortfall_after_rollover_minor, Some(20_000));
    }

    #[test]
    fn new_borrowing_used_for_interest_is_ponzi_finance_candidate() {
        let mut observation = firm(40_000, 60_000, 10_000);
        observation.interest_support.new_borrowing_used_for_interest_minor = Some(20_000);
        let result = classify_minsky_unit_cashflow(&observation).unwrap();
        assert_eq!(result.disposition, FinancingRegimeDisposition::PonziFinanceCandidate);
        assert_eq!(result.interest_shortfall_minor, Some(20_000));
        assert_eq!(result.interest_shortfall_after_complete_support_minor, Some(0));
    }

    #[test]
    fn partial_interest_support_retains_the_uncovered_remainder() {
        let mut observation = firm(40_000, 60_000, 10_000);
        observation.interest_support.new_borrowing_used_for_interest_minor = Some(5_000);
        let result = classify_minsky_unit_cashflow(&observation).unwrap();
        assert_eq!(result.disposition, FinancingRegimeDisposition::PonziFinanceCandidate);
        assert_eq!(result.interest_shortfall_minor, Some(20_000));
        assert_eq!(result.interest_shortfall_after_complete_support_minor, Some(15_000));
    }

    #[test]
    fn asset_realization_used_for_interest_is_ponzi_finance_candidate() {
        let mut observation = firm(40_000, 60_000, 10_000);
        observation.interest_support.asset_realization_used_for_interest_minor = Some(1);
        let result = classify_minsky_unit_cashflow(&observation).unwrap();
        assert_eq!(result.disposition, FinancingRegimeDisposition::PonziFinanceCandidate);
    }

    #[test]
    fn capitalized_interest_is_a_distinct_support_coordinate() {
        let mut observation = firm(40_000, 60_000, 10_000);
        observation.interest_support.interest_capitalized_minor = Some(10_000);
        let result = classify_minsky_unit_cashflow(&observation).unwrap();
        assert_eq!(result.disposition, FinancingRegimeDisposition::PonziFinanceCandidate);
    }

    #[test]
    fn interest_shortfall_without_non_operating_support_is_not_minsky_ponzi() {
        let observation = firm(40_000, 60_000, 10_000);
        let result = classify_minsky_unit_cashflow(&observation).unwrap();
        assert_eq!(result.disposition, FinancingRegimeDisposition::CashFlowDebtServiceGap);
    }

    #[test]
    fn zero_interest_principal_rollover_is_not_ponzi_finance() {
        let mut observation = firm(-5_000, 0, 20_000);
        observation.principal_refinanced_minor = Some(20_000);
        let result = classify_minsky_unit_cashflow(&observation).unwrap();
        assert_eq!(
            result.disposition,
            FinancingRegimeDisposition::SpeculativeFinanceCandidate
        );
        assert_eq!(result.interest_shortfall_minor, Some(0));
    }

    #[test]
    fn missing_principal_rollover_evidence_is_indeterminate() {
        let mut observation = firm(50_000, 20_000, 60_000);
        observation.principal_refinanced_minor = None;
        let result = classify_minsky_unit_cashflow(&observation).unwrap();
        assert_eq!(result.disposition, FinancingRegimeDisposition::Indeterminate);
        assert!(result.missing_coordinates.contains(
            &MissingFinancingCoordinate::PrincipalRefinanced
        ));
    }

    #[test]
    fn positive_support_does_not_hide_other_missing_support_coordinates() {
        let mut observation = firm(40_000, 60_000, 10_000);
        observation.interest_support.new_borrowing_used_for_interest_minor = Some(5_000);
        observation.interest_support.asset_realization_used_for_interest_minor = None;
        let result = classify_minsky_unit_cashflow(&observation).unwrap();
        assert_eq!(result.disposition, FinancingRegimeDisposition::PonziFinanceCandidate);
        assert!(result.missing_coordinates.contains(
            &MissingFinancingCoordinate::AssetRealizationUsedForInterest
        ));
    }

    #[test]
    fn missing_interest_support_does_not_force_ponzi_label() {
        let mut observation = firm(40_000, 60_000, 10_000);
        observation.interest_support.new_borrowing_used_for_interest_minor = None;
        let result = classify_minsky_unit_cashflow(&observation).unwrap();
        assert_eq!(result.disposition, FinancingRegimeDisposition::Indeterminate);
        assert!(result.missing_coordinates.contains(
            &MissingFinancingCoordinate::NewBorrowingUsedForInterest
        ));
    }

    #[test]
    fn missing_cash_flow_is_indeterminate() {
        let mut observation = firm(100_000, 5_000, 20_000);
        observation.available_cash_flow_minor = None;
        let result = classify_minsky_unit_cashflow(&observation).unwrap();
        assert_eq!(result.disposition, FinancingRegimeDisposition::Indeterminate);
        assert!(result.missing_coordinates.contains(&MissingFinancingCoordinate::AvailableCashFlow));
    }

    #[test]
    fn government_requires_a_separate_sovereign_profile() {
        let mut observation = firm(100_000, 5_000, 20_000);
        observation.subject_kind = FinancingSubjectKind::Sovereign;
        observation.cash_flow_basis = CashFlowBasis::PrimaryFiscalCashFlow;
        let result = classify_minsky_unit_cashflow(&observation).unwrap();
        assert_eq!(result.disposition, FinancingRegimeDisposition::UnsupportedProfile);
    }

    #[test]
    fn financial_institution_requires_a_separate_liquidity_profile() {
        let mut observation = firm(100_000, 5_000, 20_000);
        observation.subject_kind = FinancingSubjectKind::FinancialInstitution;
        observation.cash_flow_basis = CashFlowBasis::FinancialIntermediationCashFlow;
        let result = classify_minsky_unit_cashflow(&observation).unwrap();
        assert_eq!(result.disposition, FinancingRegimeDisposition::UnsupportedProfile);
    }

    #[test]
    fn no_current_debt_service_is_not_a_hedge_classification() {
        let observation = firm(100_000, 0, 0);
        let result = classify_minsky_unit_cashflow(&observation).unwrap();
        assert_eq!(result.disposition, FinancingRegimeDisposition::NoDebtServiceExposure);
    }

    #[test]
    fn amount_scaling_preserves_disposition() {
        let original = firm(100_000, 20_000, 150_000);
        let original_result = classify_minsky_unit_cashflow(&original).unwrap();

        let mut scaled = original.clone();
        scaled.available_cash_flow_minor = scaled.available_cash_flow_minor.map(|v| v * 100);
        scaled.interest_due_minor = scaled.interest_due_minor.map(|v| v * 100);
        scaled.principal_due_minor = scaled.principal_due_minor.map(|v| v * 100);
        scaled.principal_refinanced_minor = scaled.principal_refinanced_minor.map(|v| v * 100);
        scaled.interest_support.new_borrowing_used_for_interest_minor =
            scaled.interest_support.new_borrowing_used_for_interest_minor.map(|v| v * 100);
        scaled.interest_support.asset_realization_used_for_interest_minor =
            scaled.interest_support.asset_realization_used_for_interest_minor.map(|v| v * 100);
        scaled.interest_support.interest_capitalized_minor =
            scaled.interest_support.interest_capitalized_minor.map(|v| v * 100);

        let scaled_result = classify_minsky_unit_cashflow(&scaled).unwrap();
        assert_eq!(original_result.disposition, scaled_result.disposition);
    }

    #[test]
    fn currency_and_period_identity_are_preserved() {
        let mut observation = firm(100_000, 5_000, 20_000);
        observation.currency_code = "ZAR".into();
        observation.period_id = "2026-Q2".into();
        let result = classify_minsky_unit_cashflow(&observation).unwrap();
        assert_eq!(result.currency_code, "ZAR");
        assert_eq!(result.period_id, "2026-Q2");
    }

    #[test]
    fn mismatched_firm_cash_flow_measurement_profile_is_unsupported() {
        let mut observation = firm(100_000, 5_000, 20_000);
        observation.cash_flow_measurement_profile_id =
            HOUSEHOLD_DISPOSABLE_MEASUREMENT_PROFILE_V1.into();
        let result = classify_minsky_unit_cashflow(&observation).unwrap();
        assert_eq!(result.disposition, FinancingRegimeDisposition::UnsupportedProfile);
    }

    #[test]
    fn empty_cash_flow_measurement_profile_rejects() {
        let mut observation = firm(100_000, 5_000, 20_000);
        observation.cash_flow_measurement_profile_id.clear();
        assert!(classify_minsky_unit_cashflow(&observation).is_err());
    }

    #[test]
    fn invalid_currency_code_rejects() {
        let mut observation = firm(100_000, 5_000, 20_000);
        observation.currency_code = "usd".into();
        assert!(classify_minsky_unit_cashflow(&observation).is_err());
    }

    #[test]
    fn principal_refinanced_cannot_exceed_principal_due() {
        let mut observation = firm(50_000, 20_000, 60_000);
        observation.principal_refinanced_minor = Some(60_001);
        assert!(classify_minsky_unit_cashflow(&observation).is_err());
    }

    #[test]
    fn interest_support_cannot_exceed_interest_due() {
        let mut observation = firm(40_000, 60_000, 10_000);
        observation.interest_support.new_borrowing_used_for_interest_minor = Some(60_001);
        assert!(classify_minsky_unit_cashflow(&observation).is_err());
    }

    #[test]
    fn negative_interest_due_rejects() {
        let mut observation = firm(100_000, 5_000, 20_000);
        observation.interest_due_minor = Some(-1);
        assert!(classify_minsky_unit_cashflow(&observation).is_err());
    }

    #[test]
    fn overflowing_debt_service_total_rejects() {
        let mut observation = firm(100_000, i128::MAX, 1);
        observation.interest_support = InterestSupportEvidence::default();
        assert!(classify_minsky_unit_cashflow(&observation).is_err());
    }

    #[test]
    fn wrong_profile_id_is_unsupported_not_reinterpreted() {
        let mut observation = firm(100_000, 5_000, 20_000);
        observation.classification_profile_id = "SOME_OTHER_PROFILE".into();
        let result = classify_minsky_unit_cashflow(&observation).unwrap();
        assert_eq!(result.disposition, FinancingRegimeDisposition::UnsupportedProfile);
    }
}
