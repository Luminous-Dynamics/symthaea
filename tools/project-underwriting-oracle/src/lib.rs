//! Deterministic semantic gates for the public synthetic project-underwriting corpus.
//!
//! This evaluator qualifies input readiness and risk-calculation readiness only.
//! It does not issue investment recommendations or establish real-project bankability.

use core::cmp::Ordering;
use std::collections::HashSet;

use serde_json::{Value, json};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Disposition {
    pub case_id: String,
    pub input_disposition: String,
    pub risk_disposition: String,
    pub decision_authority: String,
    pub blockers: Vec<String>,
    pub warnings: Vec<String>,
}

impl Disposition {
    pub fn to_value(&self) -> Value {
        json!({
            "case_id": self.case_id,
            "input_disposition": self.input_disposition,
            "risk_disposition": self.risk_disposition,
            "decision_authority": self.decision_authority,
            "blockers": self.blockers,
            "warnings": self.warnings,
        })
    }
}

fn string<'a>(value: &'a Value, key: &str) -> Option<&'a str> {
    value.get(key).and_then(Value::as_str)
}

fn array<'a>(value: &'a Value, key: &str) -> &'a [Value] {
    value
        .get(key)
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[])
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct UtcTimestamp {
    year: u16,
    month: u8,
    day: u8,
    hour: u8,
    minute: u8,
    second: u8,
    fractional_seconds: String,
}

impl UtcTimestamp {
    fn compare(&self, other: &Self) -> Ordering {
        let whole_seconds = (
            self.year,
            self.month,
            self.day,
            self.hour,
            self.minute,
            self.second,
        )
            .cmp(&(
                other.year,
                other.month,
                other.day,
                other.hour,
                other.minute,
                other.second,
            ));
        if whole_seconds != Ordering::Equal {
            return whole_seconds;
        }

        // Compare decimal fractions numerically. Right-pad the shorter fraction
        // with zeroes so .1Z and .100Z denote the same instant.
        let left = self.fractional_seconds.as_bytes();
        let right = other.fractional_seconds.as_bytes();
        for index in 0..left.len().max(right.len()) {
            let left_digit = left.get(index).copied().unwrap_or(b'0');
            let right_digit = right.get(index).copied().unwrap_or(b'0');
            match left_digit.cmp(&right_digit) {
                Ordering::Equal => {}
                ordering => return ordering,
            }
        }
        Ordering::Equal
    }
}

fn parse_decimal_component(value: &[u8]) -> Option<u16> {
    if value.is_empty() || !value.iter().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    value.iter().try_fold(0u16, |number, digit| {
        number
            .checked_mul(10)?
            .checked_add(u16::from(*digit - b'0'))
    })
}

/// Parse the underwriting profile's strict UTC RFC 3339 form:
/// YYYY-MM-DDTHH:MM:SS[.fraction]Z. Offset timezones and leap seconds are
/// deliberately unsupported; accepting them would require normalization and
/// an authoritative leap-second table before any ordering decision.
fn parse_utc_timestamp(value: &str) -> Option<UtcTimestamp> {
    let bytes = value.as_bytes();
    if bytes.len() < 20
        || bytes[4] != b'-'
        || bytes[7] != b'-'
        || bytes[10] != b'T'
        || bytes[13] != b':'
        || bytes[16] != b':'
    {
        return None;
    }

    let fractional_seconds = if bytes.len() == 20 && bytes[19] == b'Z' {
        String::new()
    } else if bytes.len() >= 22
        && bytes[19] == b'.'
        && bytes.last() == Some(&b'Z')
    {
        let digits = &bytes[20..bytes.len() - 1];
        if digits.is_empty() || !digits.iter().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        std::str::from_utf8(digits).ok()?.to_owned()
    } else {
        return None;
    };

    let year = parse_decimal_component(&bytes[0..4])?;
    let month = u8::try_from(parse_decimal_component(&bytes[5..7])?).ok()?;
    let day = u8::try_from(parse_decimal_component(&bytes[8..10])?).ok()?;
    let hour = u8::try_from(parse_decimal_component(&bytes[11..13])?).ok()?;
    let minute = u8::try_from(parse_decimal_component(&bytes[14..16])?).ok()?;
    let second = u8::try_from(parse_decimal_component(&bytes[17..19])?).ok()?;

    let leap_year = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let maximum_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap_year => 29,
        2 => 28,
        _ => return None,
    };
    if day == 0
        || day > maximum_day
        || hour > 23
        || minute > 59
        || second > 59
    {
        return None;
    }

    Some(UtcTimestamp {
        year,
        month,
        day,
        hour,
        minute,
        second,
        fractional_seconds,
    })
}

fn compare_utc_timestamps(left: &str, right: &str) -> Option<Ordering> {
    Some(parse_utc_timestamp(left)?.compare(&parse_utc_timestamp(right)?))
}

fn timestamp_le(left: &str, right: &str) -> bool {
    compare_utc_timestamps(left, right)
        .is_some_and(|ordering| ordering != Ordering::Greater)
}

fn timestamp_lt(left: &str, right: &str) -> bool {
    compare_utc_timestamps(left, right) == Some(Ordering::Less)
}

fn covers_decision_time(evidence: &Value, decision_time: &str) -> bool {
    let valid_time = match evidence.get("valid_time") {
        Some(value) => value,
        None => return false,
    };
    match (
        string(valid_time, "from"),
        string(valid_time, "to"),
    ) {
        (Some(from), Some(to)) => {
            timestamp_le(from, decision_time) && timestamp_le(decision_time, to)
        }
        _ => false,
    }
}

fn find_evidence<'a>(case: &'a Value, evidence_id: &str) -> Option<&'a Value> {
    array(case, "evidence")
        .iter()
        .find(|evidence| string(evidence, "evidence_id") == Some(evidence_id))
}

fn evidence_usable(
    evidence: &Value,
    claim_id: &str,
    decision_time: &str,
    permitted_classes: &[&str],
    expected_subject: &str,
    expected_boundary: &str,
    expected_issuer_role: &str,
    require_valid_at_decision: bool,
) -> bool {
    let evidence_class = string(evidence, "evidence_class").unwrap_or_default();
    if !permitted_classes.contains(&evidence_class) {
        return false;
    }
    if string(evidence, "claim_id") != Some(claim_id)
        || string(evidence, "record_state") != Some("current")
        || string(evidence, "subject_id") != Some(expected_subject)
        || string(evidence, "boundary_id") != Some(expected_boundary)
        || string(evidence, "issuer_role") != Some(expected_issuer_role)
    {
        return false;
    }
    if string(evidence, "issuer_id").is_none_or(str::is_empty)
        || string(evidence, "boundary_id").is_none_or(str::is_empty)
    {
        return false;
    }
    let known_at = match string(evidence, "known_at") {
        Some(value) => value,
        None => return false,
    };
    if !timestamp_le(known_at, decision_time) {
        return false;
    }
    if matches!(evidence_class, "issuer_signed" | "official_source_publication")
        && string(evidence, "authenticity_status") != Some("verified")
    {
        return false;
    }
    !require_valid_at_decision || covers_decision_time(evidence, decision_time)
}

fn claim_has_evidence(
    case: &Value,
    claim_id: &str,
    decision_time: &str,
    permitted_classes: &[&str],
    expected_subject: &str,
    expected_boundary: &str,
    expected_issuer_role: &str,
    require_valid_at_decision: bool,
) -> bool {
    let claim = array(case, "claims")
        .iter()
        .find(|claim| string(claim, "claim_id") == Some(claim_id));
    let Some(claim) = claim else {
        return false;
    };
    if string(claim, "assessment") != Some("supported") {
        return false;
    }
    array(claim, "evidence_refs").iter().any(|reference| {
        let Some(evidence_id) = reference.as_str() else {
            return false;
        };
        find_evidence(case, evidence_id).is_some_and(|evidence| {
            evidence_usable(
                evidence,
                claim_id,
                decision_time,
                permitted_classes,
                expected_subject,
                expected_boundary,
                expected_issuer_role,
                require_valid_at_decision,
            )
        })
    })
}

fn has_material_source_conflict(case: &Value, decision_time: &str) -> bool {
    let critical_claims: Vec<&Value> = array(case, "claims")
        .iter()
        .filter(|claim| matches!(string(claim, "materiality"), Some("critical" | "high")))
        .collect();

    critical_claims.iter().any(|claim| {
        let claim_id = string(claim, "claim_id").unwrap_or_default();
        let referenced_subjects: HashSet<(&str, &str)> = array(claim, "evidence_refs")
            .iter()
            .filter_map(Value::as_str)
            .filter_map(|evidence_id| find_evidence(case, evidence_id))
            .filter(|evidence| {
                string(evidence, "record_state") == Some("current")
                    && string(evidence, "known_at")
                        .is_some_and(|known_at| timestamp_le(known_at, decision_time))
            })
            .filter_map(|evidence| {
                Some((string(evidence, "subject_id")?, string(evidence, "boundary_id")?))
            })
            .collect();

        array(case, "evidence").iter().any(|evidence| {
            string(evidence, "evidence_class") == Some("contradictory_document")
                && string(evidence, "claim_id") == Some(claim_id)
                && string(evidence, "record_state") == Some("current")
                && string(evidence, "known_at")
                    .is_some_and(|known_at| timestamp_le(known_at, decision_time))
                && referenced_subjects.contains(&(
                    string(evidence, "subject_id").unwrap_or_default(),
                    string(evidence, "boundary_id").unwrap_or_default(),
                ))
        })
    })
}
fn evidence_references_resolve(case: &Value) -> bool {
    let evidence = array(case, "evidence");
    let evidence_ids: HashSet<&str> = evidence
        .iter()
        .filter_map(|item| string(item, "evidence_id"))
        .collect();
    if evidence_ids.len() != evidence.len() {
        return false;
    }

    let claim_ids: HashSet<&str> = array(case, "claims")
        .iter()
        .filter_map(|item| string(item, "claim_id"))
        .collect();
    if array(case, "claims").len() != claim_ids.len()
        || evidence.iter().any(|item| {
            !claim_ids.contains(string(item, "claim_id").unwrap_or_default())
        })
    {
        return false;
    }

    if array(case, "claims").iter().any(|claim| {
        let claim_id = string(claim, "claim_id").unwrap_or_default();
        array(claim, "evidence_refs").iter().any(|reference| {
            let Some(evidence_id) = reference.as_str() else {
                return true;
            };
            find_evidence(case, evidence_id).is_none_or(|evidence| {
                string(evidence, "claim_id") != Some(claim_id)
            })
        })
    }) {
        return false;
    }

    let mut references = Vec::new();
    for claim in array(case, "claims") {
        extend_references(&mut references, claim, "evidence_refs");
    }
    if let Some(grid) = case.get("grid_connection") {
        extend_references(&mut references, grid, "evidence_refs");
    }
    if let Some(model) = case.get("physical_model") {
        extend_references(&mut references, model, "calibration_evidence_refs");
        for measurement in array(model, "measurements") {
            if let Some(reference) = string(measurement, "evidence_ref") {
                references.push(reference);
            }
        }
        if let Some(yield_assessment) = model.get("yield_assessment") {
            for component in array(yield_assessment, "uncertainty_components") {
                extend_references(&mut references, component, "evidence_refs");
            }
        }
    }
    if let Some(finance) = case.get("financial_case") {
        extend_references(&mut references, finance, "fx_evidence_refs");
        for flow in array(finance, "cash_flows") {
            extend_references(&mut references, flow, "evidence_refs");
        }
    }
    for scenario in array(case, "scenarios") {
        extend_references(&mut references, scenario, "evidence_refs");
    }
    references.into_iter().all(|reference| evidence_ids.contains(reference))
}

fn extend_references<'a>(target: &mut Vec<&'a str>, value: &'a Value, key: &str) {
    target.extend(array(value, key).iter().filter_map(Value::as_str));
}

fn model_domain_qualified(case: &Value, decision_time: &str) -> bool {
    let project = match case.get("project") {
        Some(value) => value,
        None => return false,
    };
    let model = match case.get("physical_model") {
        Some(value) => value,
        None => return false,
    };
    let scope = match model.get("qualification_scope") {
        Some(value) => value,
        None => return false,
    };
    let capacity = string(project, "capacity_mw")
        .and_then(|value| value.parse::<f64>().ok());
    let maximum = string(scope, "max_capacity_mw")
        .and_then(|value| value.parse::<f64>().ok());
    let (Some(capacity), Some(maximum)) = (capacity, maximum) else {
        return false;
    };
    let effective_from = string(scope, "effective_from").unwrap_or_default();
    let effective_until = string(scope, "effective_until").unwrap_or_default();

    string(model, "qualification") == Some("qualified")
        && capacity.is_finite()
        && maximum.is_finite()
        && capacity > 0.0
        && capacity <= maximum
        && timestamp_le(effective_from, decision_time)
        && timestamp_le(decision_time, effective_until)
}

fn model_has_independent_calibration(case: &Value, decision_time: &str) -> bool {
    let model = match case.get("physical_model") {
        Some(value) => value,
        None => return false,
    };
    let site_id = case
        .get("site")
        .and_then(|site| string(site, "site_id"))
        .unwrap_or_default();

    array(model, "calibration_evidence_refs").iter().any(|reference| {
        let Some(evidence_id) = reference.as_str() else {
            return false;
        };
        find_evidence(case, evidence_id).is_some_and(|evidence| {
            evidence_usable(
                evidence,
                "yield_baseline",
                decision_time,
                &["independently_reconciled_measurement"],
                site_id,
                "plant-metering-boundary-v1",
                "independent_verifier",
                false,
            )
        })
    })
}

fn required_evidence_gates_met(case: &Value, decision_time: &str) -> bool {
    let gates = array(case, "required_gates");
    if gates.is_empty() {
        return false;
    }
    gates.iter().all(|gate| {
        if gate.get("fail_closed").and_then(Value::as_bool) != Some(true) {
            return false;
        }
        let claim_ids: Vec<&str> = array(gate, "claim_ids")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        let permitted_classes: Vec<&str> = array(gate, "required_evidence_classes")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        let subject = string(gate, "expected_subject_id").unwrap_or_default();
        let boundary = string(gate, "expected_boundary_id").unwrap_or_default();
        let issuer_role = string(gate, "expected_issuer_role").unwrap_or_default();
        let require_valid = gate
            .get("require_valid_at_decision")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        !claim_ids.is_empty()
            && !permitted_classes.is_empty()
            && !subject.is_empty()
            && !boundary.is_empty()
            && !issuer_role.is_empty()
            && claim_ids.iter().all(|claim_id| {
                claim_has_evidence(
                    case,
                    claim_id,
                    decision_time,
                    &permitted_classes,
                    subject,
                    boundary,
                    issuer_role,
                    require_valid,
                )
            })
    })
}
fn yield_uncertainty_contract_valid(case: &Value) -> bool {
    let assessment = match case
        .get("physical_model")
        .and_then(|model| model.get("yield_assessment"))
    {
        Some(value) => value,
        None => return false,
    };
    let p50 = string(assessment, "p50_net_energy_mwh")
        .and_then(|value| value.parse::<f64>().ok());
    let p90 = string(assessment, "p90_net_energy_mwh")
        .and_then(|value| value.parse::<f64>().ok());
    let p95 = string(assessment, "p95_net_energy_mwh")
        .and_then(|value| value.parse::<f64>().ok());
    let horizon = assessment
        .get("horizon_years")
        .and_then(Value::as_u64);
    let (Some(p50), Some(p90), Some(p95), Some(horizon)) = (p50, p90, p95, horizon) else {
        return false;
    };
    p50.is_finite()
        && p90.is_finite()
        && p95.is_finite()
        && p50 > 0.0
        && p90 > 0.0
        && p95 > 0.0
        && p50 >= p90
        && p90 >= p95
        && horizon > 0
        && string(assessment, "quantile_convention") == Some("exceedance_probability")
        && !matches!(string(assessment, "method"), None | Some("not_established"))
        && !array(assessment, "uncertainty_components").is_empty()
        && array(assessment, "uncertainty_components")
            .iter()
            .all(|component| !array(component, "evidence_refs").is_empty())
}

fn valid_cash_flow_schedule(case: &Value) -> bool {
    let finance = match case.get("financial_case") {
        Some(value) => value,
        None => return false,
    };
    let currency = string(finance, "cash_flow_currency").unwrap_or_default();
    if currency.is_empty() || string(finance, "day_count") != Some("actual_365_fixed") {
        return false;
    }

    let flows = array(finance, "cash_flows");
    if flows.is_empty() {
        return false;
    }
    let mut previous_date: Option<UtcTimestamp> = None;
    for flow in flows {
        let Some(date) = string(flow, "date") else {
            return false;
        };
        let Some(parsed_date) = parse_utc_timestamp(date) else {
            return false;
        };
        if previous_date
            .as_ref()
            .is_some_and(|previous| previous.compare(&parsed_date) == Ordering::Greater)
        {
            return false;
        }
        if string(flow, "currency") != Some(currency) {
            return false;
        }
        let amount = string(flow, "amount_decimal")
            .and_then(|value| value.parse::<f64>().ok());
        if amount.is_none_or(|value| !value.is_finite()) {
            return false;
        }
        if array(flow, "evidence_refs").is_empty() {
            return false;
        }
        previous_date = Some(parsed_date);
    }
    true
}

fn has_fx_evidence(case: &Value, decision_time: &str) -> bool {
    let finance = match case.get("financial_case") {
        Some(value) => value,
        None => return false,
    };
    if string(finance, "fx_status") != Some("evidenced")
        || string(finance, "fx_rate")
            .and_then(|value| value.parse::<f64>().ok())
            .is_none_or(|rate| !rate.is_finite() || rate <= 0.0)
    {
        return false;
    }
    let fx_refs = array(finance, "fx_evidence_refs");
    fx_refs.iter().any(|reference| {
        let Some(evidence_id) = reference.as_str() else {
            return false;
        };
        find_evidence(case, evidence_id).is_some_and(|evidence| {
            evidence_usable(
                evidence,
                "fx_basis",
                decision_time,
                &["official_source_publication"],
                case.get("site")
                    .and_then(|site| string(site, "site_id"))
                    .unwrap_or_default(),
                "fx-observation-boundary-v1",
                "central_bank",
                true,
            )
        })
    })
}

pub fn evaluate_case(case: &Value) -> Disposition {
    let case_id = string(case, "case_id").unwrap_or("missing-case-id").to_owned();
    let decision_time = string(case, "decision_time").unwrap_or_default();
    let site_id = case
        .get("site")
        .and_then(|site| string(site, "site_id"))
        .unwrap_or_default();
    let mut blockers = Vec::new();
    let mut warnings = Vec::new();

    if has_material_source_conflict(case, decision_time) {
        blockers.push("MATERIAL_SOURCE_CONFLICT".to_owned());
        warnings.push(
            "Conflicting current evidence remains visible; do not majority-vote source count."
                .to_owned(),
        );
    }
    if !evidence_references_resolve(case) {
        blockers.push("EVIDENCE_REFERENCE_INTEGRITY_FAILURE".to_owned());
    }
    if !required_evidence_gates_met(case, decision_time) {
        blockers.push("REQUIRED_EVIDENCE_GATE_FAILED".to_owned());
    }

    let grid = case.get("grid_connection");
    let grid_subject = grid
        .and_then(|value| string(value, "point_of_connection_id"))
        .unwrap_or_default();
    let grid_status = grid
        .and_then(|value| string(value, "status"))
        .unwrap_or_default();
    let requested = grid
        .and_then(|value| string(value, "requested_capacity_mw"))
        .and_then(|value| value.parse::<f64>().ok());
    let allocated = grid
        .and_then(|value| string(value, "allocated_capacity_mw"))
        .and_then(|value| value.parse::<f64>().ok());
    let grid_boundary = format!("grid-poc-{grid_subject}");
    let grid_evidence = claim_has_evidence(
        case,
        "grid_right",
        decision_time,
        &["issuer_signed"],
        grid_subject,
        &grid_boundary,
        "system_operator",
        true,
    );
    if !matches!(grid_status, "connection_agreement_signed" | "energized")
        || !grid_evidence
        || requested.zip(allocated).is_none_or(|(request, allocation)| {
            !request.is_finite()
                || !allocation.is_finite()
                || request <= 0.0
                || allocation < request
        })
    {
        blockers.push("GRID_EVIDENCE_BELOW_REQUIRED_CLASS".to_owned());
    }

    if !model_domain_qualified(case, decision_time)
        || !claim_has_evidence(
            case,
            "physical_performance",
            decision_time,
            &["validated_model_output"],
            site_id,
            "plant-ac-boundary-v1",
            "model_registry",
            false,
        )
        || !model_has_independent_calibration(case, decision_time)
    {
        blockers.push("PHYSICAL_MODEL_OUTSIDE_QUALIFIED_DOMAIN".to_owned());
    }

    if !yield_uncertainty_contract_valid(case) {
        blockers.push("YIELD_UNCERTAINTY_CONTRACT_INVALID".to_owned());
    }

    if !claim_has_evidence(
        case,
        "yield_baseline",
        decision_time,
        &["independently_reconciled_measurement"],
        site_id,
        "plant-metering-boundary-v1",
        "independent_verifier",
        false,
    ) {
        blockers.push("YIELD_BASELINE_NOT_RECONCILED".to_owned());
    }

    if !claim_has_evidence(
        case,
        "revenue_tariff",
        decision_time,
        &["issuer_signed"],
        site_id,
        "project-offtake-boundary-v1",
        "offtaker",
        true,
    ) {
        blockers.push("NO_DECISION_TIME_VALID_TARIFF_EVIDENCE".to_owned());
        let future_known_tariff = array(case, "evidence").iter().any(|evidence| {
            string(evidence, "claim_id") == Some("revenue_tariff")
                && string(evidence, "known_at")
                    .is_some_and(|known_at| timestamp_lt(decision_time, known_at))
        });
        if future_known_tariff {
            warnings.push(
                "Evidence with known_at after decision_time must be excluded even when valid_time overlaps."
                    .to_owned(),
            );
        }
    }

    if !claim_has_evidence(
        case,
        "capex_basis",
        decision_time,
        &["issuer_signed"],
        site_id,
        "project-epc-cost-boundary-v1",
        "epc_contractor",
        true,
    ) {
        blockers.push("CAPEX_BASIS_NOT_QUALIFIED".to_owned());
    }

    if !valid_cash_flow_schedule(case) {
        blockers.push("CASH_FLOW_SCHEDULE_INVALID".to_owned());
    }

    let finance = case.get("financial_case");
    let reporting_currency = finance
        .and_then(|value| string(value, "reporting_currency"))
        .unwrap_or_default();
    let cash_flow_currency = finance
        .and_then(|value| string(value, "cash_flow_currency"))
        .unwrap_or_default();
    if reporting_currency != cash_flow_currency && !has_fx_evidence(case, decision_time) {
        blockers.push("REPORTING_CURRENCY_CONVERSION_MISSING".to_owned());
    }

    let dependence = array(case, "scenarios")
        .first()
        .and_then(|scenario| string(scenario, "dependence"))
        .unwrap_or("unknown");
    let risk_disposition = match dependence {
        "joint_modelled" | "common_factor_modelled" => {
            "scenario_model_qualified_for_synthetic_use"
        }
        "independence_assumed" => {
            warnings.push(
                "Independence is an explicit assumption; joint tail metrics are not robust to dependence misspecification."
                    .to_owned(),
            );
            "dependence_assumption_only"
        }
        _ => {
            warnings.push(
                "Do not report joint tail-risk probabilities as calibrated when dependence is unknown."
                    .to_owned(),
            );
            "indeterminate"
        }
    };

    blockers.sort();
    blockers.dedup();
    warnings.sort();
    warnings.dedup();

    Disposition {
        case_id,
        input_disposition: if blockers.is_empty() {
            "eligible_for_synthetic_valuation".to_owned()
        } else {
            "blocked".to_owned()
        },
        risk_disposition: if blockers.is_empty() {
            risk_disposition.to_owned()
        } else {
            "not_evaluated".to_owned()
        },
        decision_authority: "none".to_owned(),
        blockers,
        warnings,
    }
}

pub fn evaluate_corpus(corpus: &Value) -> Vec<Disposition> {
    array(corpus, "cases").iter().map(evaluate_case).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn public_corpus() -> Value {
        serde_json::from_str(include_str!(
            "../../../docs/research/project-underwriting/v1/public-cases.json"
        ))
        .expect("public corpus must be valid JSON")
    }

    fn reference() -> Value {
        serde_json::from_str(include_str!(
            "../../../docs/research/project-underwriting/v1/reference-expected.json"
        ))
        .expect("reference outcomes must be valid JSON")
    }

    #[test]
    fn strict_utc_timestamp_parser_rejects_malformed_calendar_and_clock_values() {
        for invalid in [
            "not-a-timestampZ",
            "2026-13-01T00:00:00Z",
            "2026-02-29T00:00:00Z",
            "2024-02-30T00:00:00Z",
            "2026-08-01T24:00:00Z",
            "2026-08-01T23:60:00Z",
            "2026-08-01T23:59:60Z",
            "2026-08-01T23:59:59+00:00",
            "2026-08-01T23:59:59z",
            "2026-08-01T23:59:59.Z",
            "2026-08-01T23:59:59.abZ",
        ] {
            assert!(
                parse_utc_timestamp(invalid).is_none(),
                "invalid timestamp unexpectedly parsed: {invalid}"
            );
            assert!(!timestamp_le(invalid, "2026-08-02T00:00:00Z"));
        }

        assert!(parse_utc_timestamp("2024-02-29T23:59:59Z").is_some());
        assert!(parse_utc_timestamp("2026-08-01T23:59:59.123456789012Z").is_some());
    }

    #[test]
    fn fractional_seconds_are_compared_numerically_not_lexically() {
        let earlier = "2026-08-01T00:00:00.1Z";
        let later = "2026-08-01T00:00:00.1001Z";
        assert!(timestamp_le(earlier, later));
        assert!(!timestamp_le(later, earlier));
        assert!(timestamp_le(
            "2026-08-01T00:00:00.1Z",
            "2026-08-01T00:00:00.1000Z"
        ));
    }

    #[test]
    fn fractional_future_known_tariff_cannot_cross_decision_frontier() {
        let mut corpus = public_corpus();
        let case = corpus["cases"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|item| item["case_id"] == "solar-storage-base-001")
            .unwrap();
        case["decision_time"] = json!("2026-08-01T00:00:00.1Z");
        let tariff = case["evidence"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|item| item["evidence_id"] == "ev_tariff")
            .unwrap();
        tariff["known_at"] = json!("2026-08-01T00:00:00.1001Z");

        let result = evaluate_case(case);
        assert!(result
            .blockers
            .iter()
            .any(|value| value == "NO_DECISION_TIME_VALID_TARIFF_EVIDENCE"));
        assert!(result.warnings.iter().any(|value| {
            value.contains("known_at after decision_time")
        }));
    }

    #[test]
    fn cash_flow_schedule_rejects_fractional_timestamp_lookahead_order() {
        let mut corpus = public_corpus();
        let case = corpus["cases"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|item| item["case_id"] == "solar-storage-base-001")
            .unwrap();

        {
            let flows = case["financial_case"]["cash_flows"]
                .as_array_mut()
                .unwrap();
            flows[0]["date"] = json!("2026-12-01T00:00:00.1001Z");
            flows[1]["date"] = json!("2026-12-01T00:00:00.1Z");
        }
        assert!(!valid_cash_flow_schedule(case));

        case["financial_case"]["cash_flows"][0]["date"] = json!("not-a-dateZ");
        assert!(!valid_cash_flow_schedule(case));
    }

    #[test]
    fn public_cases_match_transparent_reference_dispositions() {
        let results = evaluate_corpus(&public_corpus());
        let reference_data = reference();
        let expected = reference_data["expected"].as_array().unwrap();
        assert_eq!(results.len(), expected.len());
        for result in results {
            let expected_case = expected
                .iter()
                .find(|item| item["case_id"] == result.case_id)
                .expect("every case must have one expected disposition");
            assert_eq!(result.to_value()["input_disposition"], expected_case["input_disposition"]);
            assert_eq!(result.to_value()["risk_disposition"], expected_case["risk_disposition"]);
            assert_eq!(result.to_value()["decision_authority"], expected_case["decision_authority"]);
            assert_eq!(result.to_value()["blockers"], expected_case["blockers"]);
            assert_eq!(result.to_value()["warnings"], expected_case["warnings"]);
        }
    }

    #[test]
    fn future_known_tariff_is_excluded_from_decision_frontier() {
        let mut corpus = public_corpus();
        let case = corpus["cases"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|item| item["case_id"] == "solar-storage-base-001")
            .unwrap();
        let tariff = case["evidence"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|item| item["evidence_id"] == "ev_tariff")
            .unwrap();
        tariff["known_at"] = json!("2026-08-02T00:00:00Z");
        let result = evaluate_case(case);
        assert!(result.blockers.iter().any(|value| value == "NO_DECISION_TIME_VALID_TARIFF_EVIDENCE"));
    }

    #[test]
    fn site_or_point_of_connection_substitution_is_rejected() {
        let mut corpus = public_corpus();
        let case = corpus["cases"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|item| item["case_id"] == "solar-storage-base-001")
            .unwrap();
        let grid = case["evidence"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|item| item["evidence_id"] == "ev_grid_agreement")
            .unwrap();
        grid["subject_id"] = json!("different-point-of-connection");
        let result = evaluate_case(case);
        assert!(result.blockers.iter().any(|value| value == "GRID_EVIDENCE_BELOW_REQUIRED_CLASS"));
    }

    #[test]
    fn unknown_dependence_does_not_become_a_joint_tail_probability() {
        let corpus = public_corpus();
        let case = corpus["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|item| item["case_id"] == "joint-dependence-unknown-006")
            .unwrap();
        let result = evaluate_case(case);
        assert_eq!(result.input_disposition, "eligible_for_synthetic_valuation");
        assert_eq!(result.risk_disposition, "indeterminate");
    }

    #[test]
    fn an_out_of_domain_model_is_not_qualified_by_its_label() {
        let corpus = public_corpus();
        let case = corpus["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|item| item["case_id"] == "model-domain-exceeded-003")
            .unwrap();
        let result = evaluate_case(case);
        assert!(result.blockers.iter().any(|value| value == "PHYSICAL_MODEL_OUTSIDE_QUALIFIED_DOMAIN"));
    }

    #[test]
    fn a_gate_with_an_unexpected_issuer_role_fails_closed() {
        let mut corpus = public_corpus();
        let case = corpus["cases"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|item| item["case_id"] == "solar-storage-base-001")
            .unwrap();
        case["required_gates"][0]["expected_issuer_role"] = json!("developer");
        let result = evaluate_case(case);
        assert!(result.blockers.iter().any(|value| value == "REQUIRED_EVIDENCE_GATE_FAILED"));
    }
    #[test]
    fn p90_must_not_exceed_p50_under_exceedance_convention() {
        let mut corpus = public_corpus();
        let case = corpus["cases"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|item| item["case_id"] == "solar-storage-base-001")
            .unwrap();
        case["physical_model"]["yield_assessment"]["p90_net_energy_mwh"] = json!("230000");
        let result = evaluate_case(case);
        assert!(result.blockers.iter().any(|value| value == "YIELD_UNCERTAINTY_CONTRACT_INVALID"));
    }

    #[test]
    fn claim_cannot_borrow_evidence_from_another_claim() {
        let mut corpus = public_corpus();
        let case = corpus["cases"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|item| item["case_id"] == "solar-storage-base-001")
            .unwrap();
        let tariff = case["claims"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|item| item["claim_id"] == "revenue_tariff")
            .unwrap();
        tariff["evidence_refs"] = json!(["ev_capex"]);
        let result = evaluate_case(case);
        assert!(result.blockers.iter().any(|value| value == "EVIDENCE_REFERENCE_INTEGRITY_FAILURE"));
    }
    #[test]
    fn dangling_evidence_reference_fails_closed() {
        let mut corpus = public_corpus();
        let case = corpus["cases"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|item| item["case_id"] == "solar-storage-base-001")
            .unwrap();
        case["evidence"]
            .as_array_mut()
            .unwrap()
            .retain(|item| item["evidence_id"] != "ev_grid_agreement");
        let result = evaluate_case(case);
        assert!(result.blockers.iter().any(|value| value == "EVIDENCE_REFERENCE_INTEGRITY_FAILURE"));
    }

    #[test]
    fn evidence_from_another_boundary_cannot_satisfy_a_gate() {
        let mut corpus = public_corpus();
        let case = corpus["cases"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|item| item["case_id"] == "solar-storage-base-001")
            .unwrap();
        let tariff = case["evidence"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|item| item["evidence_id"] == "ev_tariff")
            .unwrap();
        tariff["boundary_id"] = json!("different-project-offtake-boundary");
        let result = evaluate_case(case);
        assert!(result.blockers.iter().any(|value| value == "NO_DECISION_TIME_VALID_TARIFF_EVIDENCE"));
    }

    #[test]
    fn issuer_signature_without_verified_authenticity_is_rejected() {
        let mut corpus = public_corpus();
        let case = corpus["cases"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|item| item["case_id"] == "solar-storage-base-001")
            .unwrap();
        let tariff = case["evidence"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|item| item["evidence_id"] == "ev_tariff")
            .unwrap();
        tariff["authenticity_status"] = json!("unverified");
        let result = evaluate_case(case);
        assert!(result.blockers.iter().any(|value| value == "NO_DECISION_TIME_VALID_TARIFF_EVIDENCE"));
    }

    #[test]
    fn evidence_with_a_disputed_record_state_cannot_satisfy_a_gate() {
        let mut corpus = public_corpus();
        let case = corpus["cases"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|item| item["case_id"] == "solar-storage-base-001")
            .unwrap();
        let grid = case["evidence"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|item| item["evidence_id"] == "ev_grid_agreement")
            .unwrap();
        grid["record_state"] = json!("disputed");
        let result = evaluate_case(case);
        assert!(result.blockers.iter().any(|value| value == "GRID_EVIDENCE_BELOW_REQUIRED_CLASS"));
    }
}
