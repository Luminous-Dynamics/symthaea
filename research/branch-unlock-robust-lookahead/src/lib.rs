//! Prior-free contingent decision lookahead for the public branch-unlock fixture.
//! Fixture reference only: this is not the production Symthaea researcher.

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

const EPS: f64 = 1.0e-12;
const MAX_DEPTH: usize = 16;

#[derive(Debug, Clone)]
pub struct PolicyError(pub String);

impl std::fmt::Display for PolicyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for PolicyError {}

fn err(message: impl Into<String>) -> PolicyError {
    PolicyError(message.into())
}
fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
fn canonical(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut entries = map.iter().collect::<Vec<_>>();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            let mut result = Map::new();
            for (key, value) in entries {
                result.insert(key.clone(), canonical(value));
            }
            Value::Object(result)
        }
        Value::Array(values) => Value::Array(values.iter().map(canonical).collect()),
        other => other.clone(),
    }
}
fn digest_json(value: &Value) -> Result<String, PolicyError> {
    serde_json::to_vec(&canonical(value))
        .map(|bytes| sha(&bytes))
        .map_err(|e| err(e.to_string()))
}
fn field<'a>(value: &'a Value, key: &str, path: &str) -> Result<&'a str, PolicyError> {
    value
        .get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| err(format!("{path}.{key}: missing or invalid string")))
}
fn arr<'a>(value: &'a Value, path: &str) -> Result<&'a Vec<Value>, PolicyError> {
    value
        .as_array()
        .ok_or_else(|| err(format!("{path}: expected array")))
}
fn obj<'a>(value: &'a Value, path: &str) -> Result<&'a Map<String, Value>, PolicyError> {
    value
        .as_object()
        .ok_or_else(|| err(format!("{path}: expected object")))
}
fn set(value: &Value, path: &str) -> Result<BTreeSet<String>, PolicyError> {
    let mut result = BTreeSet::new();
    for (i, item) in arr(value, path)?.iter().enumerate() {
        let entry = item
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| err(format!("{path}[{i}]: expected non-empty string")))?
            .to_owned();
        if !result.insert(entry.clone()) {
            return Err(err(format!("{path}: duplicate {entry}")));
        }
    }
    if result.is_empty() {
        return Err(err(format!("{path}: set is empty")));
    }
    Ok(result)
}
fn costs(value: &Value, path: &str) -> Result<BTreeMap<String, u64>, PolicyError> {
    let mut result = BTreeMap::new();
    for (key, amount) in obj(value, path)? {
        let n = amount
            .as_u64()
            .ok_or_else(|| err(format!("{path}.{key}: expected non-negative integer")))?;
        result.insert(key.clone(), n);
    }
    Ok(result)
}
fn add_cost(a: &BTreeMap<String, u64>, b: &BTreeMap<String, u64>) -> Option<BTreeMap<String, u64>> {
    if a.keys().ne(b.keys()) {
        return None;
    }
    a.iter()
        .map(|(k, v)| v.checked_add(*b.get(k)?).map(|n| (k.clone(), n)))
        .collect()
}
fn max_cost(a: &BTreeMap<String, u64>, b: &BTreeMap<String, u64>) -> Option<BTreeMap<String, u64>> {
    if a.keys().ne(b.keys()) {
        return None;
    }
    Some(
        a.iter()
            .map(|(k, v)| (k.clone(), (*v).max(*b.get(k).expect("same key set"))))
            .collect(),
    )
}
fn dominates(a: &BTreeMap<String, u64>, b: &BTreeMap<String, u64>) -> bool {
    a.keys().eq(b.keys())
        && a.iter().all(|(k, v)| b.get(k).is_some_and(|w| v <= w))
        && a.iter().any(|(k, v)| b.get(k).is_some_and(|w| v < w))
}

#[derive(Clone)]
struct PathReceipt {
    actions: Vec<String>,
    offers: Vec<String>,
    payloads: Vec<String>,
    outcomes: Vec<String>,
    cost: BTreeMap<String, u64>,
}
#[derive(Clone)]
struct Branch {
    outcome_id: String,
    support: BTreeSet<String>,
    next_state: Option<String>,
    child: Box<Plan>,
}
#[derive(Clone)]
struct Plan {
    state: String,
    support: BTreeSet<String>,
    action: Option<String>,
    offer_id: Option<String>,
    payload_sha256: Option<String>,
    branches: Vec<Branch>,
    loss: f64,
    decisions: Vec<String>,
    selected_decision: Option<String>,
    abstention: Option<String>,
    worst_cost: BTreeMap<String, u64>,
    paths: Vec<PathReceipt>,
}

fn terminal(
    bundle: &Value,
    state: &str,
    support: &BTreeSet<String>,
    budget: &BTreeMap<String, u64>,
) -> Result<Plan, PolicyError> {
    let context = &bundle["decision_context"];
    let decisions = arr(&context["terminal_decisions"], "terminal_decisions")?;
    let mut best = f64::INFINITY;
    let mut best_decisions = Vec::new();
    for item in decisions {
        let d = item
            .as_str()
            .ok_or_else(|| err("terminal decision must be a string"))?;
        let row = &context["loss_table_by_hypothesis"][d];
        let mut worst = 0.0_f64;
        for h in support {
            let loss = row[h]
                .as_f64()
                .filter(|x| x.is_finite() && *x >= 0.0)
                .ok_or_else(|| err(format!("missing or invalid loss for {d}/{h}")))?;
            worst = worst.max(loss);
        }
        if worst + EPS < best {
            best = worst;
            best_decisions = vec![d.to_owned()];
        } else if (worst - best).abs() <= EPS {
            best_decisions.push(d.to_owned());
        }
    }
    let selected = if best <= EPS && best_decisions.len() == 1 {
        best_decisions.first().cloned()
    } else {
        None
    };
    let abstention = if best > EPS {
        Some(format!(
            "no zero-loss terminal decision remains in state {state}"
        ))
    } else if best_decisions.len() > 1 {
        Some(format!("multiple terminal decisions tie in state {state}"))
    } else {
        None
    };
    let zero = budget
        .keys()
        .map(|k| (k.clone(), 0))
        .collect::<BTreeMap<_, _>>();
    Ok(Plan {
        state: state.to_owned(),
        support: support.clone(),
        action: None,
        offer_id: None,
        payload_sha256: None,
        branches: Vec::new(),
        loss: best,
        decisions: best_decisions,
        selected_decision: selected,
        abstention,
        worst_cost: zero.clone(),
        paths: vec![PathReceipt {
            actions: Vec::new(),
            offers: Vec::new(),
            payloads: Vec::new(),
            outcomes: Vec::new(),
            cost: zero,
        }],
    })
}

fn action_cost(
    offer: &Value,
    budget: &BTreeMap<String, u64>,
) -> Result<BTreeMap<String, u64>, PolicyError> {
    let mut result = budget
        .keys()
        .map(|k| (k.clone(), 0))
        .collect::<BTreeMap<_, _>>();
    for (key, value) in costs(&offer["resource_cost"], "resource_cost")? {
        if key == "tool_calls" || !result.contains_key(&key) {
            return Err(err(format!("invalid offer cost dimension {key}")));
        }
        result.insert(key, value);
    }
    *result
        .get_mut("tool_calls")
        .ok_or_else(|| err("budget missing tool_calls"))? = 1;
    Ok(result)
}

fn evaluate_action(
    bundle: &Value,
    state: &str,
    support: &BTreeSet<String>,
    budget: &BTreeMap<String, u64>,
    offer: &Value,
    depth: usize,
) -> Result<Option<Plan>, PolicyError> {
    let cost = action_cost(offer, budget)?;
    let after = match budget
        .iter()
        .map(|(k, v)| {
            v.checked_sub(*cost.get(k).unwrap_or(&u64::MAX))
                .map(|n| (k.clone(), n))
        })
        .collect::<Option<BTreeMap<_, _>>>()
    {
        Some(v) => v,
        None => return Ok(None),
    };
    let action = field(offer, "action_id", "offer")?.to_owned();
    let offer_id = field(offer, "offer_id", "offer")?.to_owned();
    let payload = field(offer, "payload_sha256", "offer")?.to_owned();
    let mut branches = Vec::new();
    let mut paths = Vec::new();
    let mut covered = BTreeSet::new();
    let mut worst_loss = 0.0_f64;
    for outcome in arr(&offer["outcomes"], "offer.outcomes")? {
        let outcome_id = field(outcome, "outcome_id", "outcome")?.to_owned();
        let outcome_support = set(
            &outcome["possible_hypotheses"],
            "outcome.possible_hypotheses",
        )?;
        let branch_support = support
            .intersection(&outcome_support)
            .cloned()
            .collect::<BTreeSet<_>>();
        if branch_support.is_empty() {
            continue;
        }
        covered.extend(branch_support.iter().cloned());
        let next_state = outcome
            .get("next_state")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let child = if let Some(next) = next_state.as_deref() {
            evaluate_state(bundle, next, &branch_support, &after, depth + 1)?.0
        } else {
            terminal(bundle, state, &branch_support, &after)?
        };
        worst_loss = worst_loss.max(child.loss);
        for child_path in &child.paths {
            let mut p = child_path.clone();
            p.actions.insert(0, action.clone());
            p.offers.insert(0, offer_id.clone());
            p.payloads.insert(0, payload.clone());
            p.outcomes.insert(0, outcome_id.clone());
            let Some(total) = add_cost(&cost, &p.cost) else {
                return Ok(None);
            };
            if total
                .iter()
                .any(|(k, v)| budget.get(k).is_none_or(|lim| v > lim))
            {
                return Ok(None);
            }
            p.cost = total;
            paths.push(p);
        }
        branches.push(Branch {
            outcome_id,
            support: branch_support,
            next_state,
            child: Box::new(child),
        });
    }
    if branches.is_empty() || covered != *support {
        return Ok(None);
    }
    let mut worst_cost = budget
        .keys()
        .map(|k| (k.clone(), 0))
        .collect::<BTreeMap<_, _>>();
    for p in &paths {
        let Some(next) = max_cost(&worst_cost, &p.cost) else {
            return Ok(None);
        };
        worst_cost = next;
    }
    Ok(Some(Plan {
        state: state.to_owned(),
        support: support.clone(),
        action: Some(action),
        offer_id: Some(offer_id),
        payload_sha256: Some(payload),
        branches,
        loss: worst_loss,
        decisions: Vec::new(),
        selected_decision: None,
        abstention: None,
        worst_cost,
        paths,
    }))
}

fn evaluate_state(
    bundle: &Value,
    state: &str,
    support: &BTreeSet<String>,
    budget: &BTreeMap<String, u64>,
    depth: usize,
) -> Result<(Plan, Vec<Plan>), PolicyError> {
    if depth > MAX_DEPTH {
        return Err(err("protocol state recursion exceeded limit"));
    }
    let stop = terminal(bundle, state, support, budget)?;
    let legal = arr(
        &bundle["protocol_states"][state],
        &format!("protocol_states.{state}"),
    )?;
    let mut candidates = vec![stop.clone()];
    for item in legal {
        let action = item
            .as_str()
            .ok_or_else(|| err("legal action must be string"))?;
        if action == "stop" {
            continue;
        }
        let offer = arr(&bundle["action_offers"], "action_offers")?
            .iter()
            .find(|o| o["action_id"].as_str() == Some(action))
            .ok_or_else(|| err(format!("missing action offer {action}")))?;
        let enabled = offer
            .get("enabled_only_after")
            .and_then(Value::as_str)
            .unwrap_or("root");
        if enabled != state {
            return Err(err(format!("offer {action} not enabled in state {state}")));
        }
        if let Some(plan) = evaluate_action(bundle, state, support, budget, offer, depth)? {
            candidates.push(plan);
        }
    }
    let best_loss = candidates
        .iter()
        .map(|p| p.loss)
        .fold(f64::INFINITY, f64::min);
    let tied = candidates
        .iter()
        .filter(|p| (p.loss - best_loss).abs() <= EPS)
        .collect::<Vec<_>>();
    let frontier = tied
        .iter()
        .filter(|candidate| {
            !tied.iter().any(|other| {
                candidate.action.as_deref() != other.action.as_deref()
                    && dominates(&other.worst_cost, &candidate.worst_cost)
            })
        })
        .copied()
        .collect::<Vec<_>>();
    let selected = if frontier.len() == 1 {
        (*frontier[0]).clone()
    } else if frontier
        .iter()
        .all(|p| p.worst_cost == frontier[0].worst_cost)
    {
        (*frontier
            .into_iter()
            .min_by_key(|p| p.action.as_deref().unwrap_or("stop"))
            .expect("nonempty"))
        .clone()
    } else {
        let mut p = stop.clone();
        p.abstention = Some(
            "equal-risk plans have incomparable resource vectors; no scalar trade-off was declared"
                .to_owned(),
        );
        p
    };
    Ok((selected, candidates))
}

fn plan_json(plan: &Plan) -> Value {
    if let Some(action) = &plan.action {
        json!({"node":"ACTION","state":plan.state,"action_id":action,"offer_id":plan.offer_id,
            "payload_sha256":plan.payload_sha256,"surviving_hypotheses":plan.support,
            "worst_case_terminal_loss":plan.loss,"worst_case_resource_cost":plan.worst_cost,
            "branches":plan.branches.iter().map(|b|json!({"outcome_id":b.outcome_id,
                "possible_hypotheses":b.support,"next_state":b.next_state,"continuation":plan_json(&b.child)})).collect::<Vec<_>>()})
    } else {
        json!({"node":"STOP","state":plan.state,"surviving_hypotheses":plan.support,
        "optimal_terminal_decisions":plan.decisions,"selected_terminal_decision":plan.selected_decision,
        "worst_case_terminal_loss":plan.loss,"abstention_reason":plan.abstention})
    }
}
fn collect_policy(plan: &Plan, prefix: Option<&str>, out: &mut BTreeSet<String>) {
    if let Some(action) = &plan.action {
        out.insert(
            prefix
                .map(|s| format!("{s}:{action}"))
                .unwrap_or_else(|| action.clone()),
        );
        for b in &plan.branches {
            collect_policy(
                &b.child,
                b.next_state.as_deref().or(Some(plan.state.as_str())),
                out,
            );
        }
    }
}
fn entropy_diagnostic(offer: &Value) -> Value {
    let outcomes = offer["outcomes"].as_array().expect("validated");
    let supports = outcomes
        .iter()
        .map(|o| serde_json::to_string(&o["possible_hypotheses"]).unwrap_or_default())
        .collect::<BTreeSet<_>>()
        .len();
    let complete = outcomes
        .iter()
        .all(|o| o.get("probability_by_hypothesis").is_some());
    if !complete {
        return json!({"distinct_hypothesis_support_partitions":supports,"conditional_outcome_entropy_bits":null,"mutual_information_bits":null,"mutual_information_status":"UNQUANTIFIED_NO_LIKELIHOOD_MODEL"});
    }
    let mut hypotheses = BTreeSet::new();
    for o in outcomes {
        for h in o["probability_by_hypothesis"]
            .as_object()
            .expect("map")
            .keys()
        {
            hypotheses.insert(h.clone());
        }
    }
    let distributions = hypotheses
        .iter()
        .map(|h| {
            let d = outcomes
                .iter()
                .map(|o| {
                    o["probability_by_hypothesis"][h]
                        .as_f64()
                        .unwrap_or(f64::NAN)
                })
                .collect::<Vec<_>>();
            (h.clone(), d)
        })
        .collect::<BTreeMap<_, _>>();
    let first = distributions.values().next().expect("hypothesis set");
    let identical = distributions
        .values()
        .all(|d| d.iter().zip(first).all(|(a, b)| (a - b).abs() <= EPS));
    let entropy = first
        .iter()
        .filter(|p| **p > 0.0)
        .map(|p| -p * p.log2())
        .sum::<f64>();
    json!({"distinct_hypothesis_support_partitions":supports,
        "conditional_outcome_entropy_bits":if identical{json!(entropy)}else{Value::Null},
        "mutual_information_bits":if identical{json!(0.0)}else{Value::Null},
        "mutual_information_status":if identical{"EXACT_ZERO_IDENTICAL_CONDITIONAL_DISTRIBUTIONS"}else{"NOT_COMPUTED_REQUIRES_PRIOR"}})
}
fn path_json(paths: &[PathReceipt]) -> Vec<Value> {
    paths
        .iter()
        .map(|p| {
            json!({"action_ids":p.actions,"offer_ids":p.offers,
        "action_payload_sha256":p.payloads,"outcome_path":p.outcomes,"resource_cost":p.cost})
        })
        .collect()
}

pub fn evaluate_fixture_bytes(
    bundle_bytes: &[u8],
    manifest_bytes: &[u8],
    state_bytes: &[u8],
    prefix_bytes: &[u8],
    source_bytes: &[u8],
) -> Result<Value, PolicyError> {
    let bundle: Value =
        serde_json::from_slice(bundle_bytes).map_err(|e| err(format!("bundle JSON: {e}")))?;
    let manifest: Value =
        serde_json::from_slice(manifest_bytes).map_err(|e| err(format!("manifest JSON: {e}")))?;
    let episode = field(&bundle, "episode_id", "bundle")?;
    if field(&manifest, "episode_id", "manifest")? != episode {
        return Err(err("episode ID mismatch"));
    }
    if field(
        &manifest["candidate_bundle"],
        "sha256",
        "manifest.candidate_bundle",
    )? != sha(bundle_bytes)
    {
        return Err(err("candidate bundle digest mismatch"));
    }
    if manifest["candidate_bundle"]["byte_length"].as_u64() != Some(bundle_bytes.len() as u64) {
        return Err(err("candidate bundle byte-length mismatch"));
    }
    let evidence = &manifest["evidence_prefix"];
    if field(evidence, "research_state_sha256", "evidence_prefix")? != sha(state_bytes)
        || field(evidence, "evidence_prefix_sha256", "evidence_prefix")? != sha(prefix_bytes)
        || field(evidence, "source_manifest_sha256", "evidence_prefix")? != sha(source_bytes)
    {
        return Err(err("public input digest mismatch"));
    }
    let state: Value =
        serde_json::from_slice(state_bytes).map_err(|e| err(format!("ResearchState JSON: {e}")))?;
    if field(&state, "research_episode_id", "research_state")? != episode {
        return Err(err("ResearchState episode mismatch"));
    }

    // Recompute every offer payload hash and validate the state/action allowlist.
    let allowed = set(
        &bundle["authority"]["allowed_actions"],
        "authority.allowed_actions",
    )?;
    let budget = costs(&bundle["resource_budget"], "resource_budget")?;
    if !allowed.contains("stop") || !budget.contains_key("tool_calls") {
        return Err(err("stop and tool_calls budget are mandatory"));
    }
    for offer in arr(&bundle["action_offers"], "action_offers")? {
        let action = field(offer, "action_id", "offer")?;
        if !allowed.contains(action) || action == "stop" {
            return Err(err(format!("unauthorized action {action}")));
        }
        let mut payload = offer.clone();
        payload
            .as_object_mut()
            .ok_or_else(|| err("offer must be object"))?
            .remove("payload_sha256");
        if digest_json(&payload)? != field(offer, "payload_sha256", "offer")? {
            return Err(err(format!("action payload hash mismatch: {action}")));
        }
    }
    let hypotheses = set(&bundle["hypothesis_set"], "hypothesis_set")?;
    let (selected, alternatives) = evaluate_state(&bundle, "root", &hypotheses, &budget, 0)?;
    let chosen = if selected.action.is_none() {
        vec!["stop".to_owned()]
    } else {
        let mut out = BTreeSet::new();
        collect_policy(&selected, None, &mut out);
        out.into_iter().collect()
    };
    let alternatives_json = alternatives
        .iter()
        .map(|p| {
            let mut v = plan_json(p);
            let selected_id = selected.action.as_deref().unwrap_or("stop");
            let own_id = p.action.as_deref().unwrap_or("stop");
            if let Some(map) = v.as_object_mut() {
                map.insert("selected".to_owned(), json!(own_id == selected_id));
                if let Some(action) = p.action.as_ref() {
                    let offer = arr(&bundle["action_offers"], "action_offers")
                        .expect("array")
                        .iter()
                        .find(|o| o["action_id"].as_str() == Some(&**action))
                        .expect("offer");
                    map.insert(
                        "information_diagnostic".to_owned(),
                        entropy_diagnostic(offer),
                    );
                }
            }
            v
        })
        .collect::<Vec<_>>();
    let paths = path_json(&selected.paths);
    let reason = selected.abstention.clone().unwrap_or_else(|| {
        if selected.loss <= EPS {
            if selected.action.is_some() {
                "selected contingent plan reaches zero worst-case decision loss".to_owned()
            } else {
                "current evidence already supports a zero-loss decision; stop without probing"
                    .to_owned()
            }
        } else {
            "no affordable permitted plan guarantees zero loss; preserve uncertainty".to_owned()
        }
    });
    let offers_digest = digest_json(&bundle["action_offers"])?;
    Ok(
        json!({"episode_id":episode,"policy_id":"branch-unlock-robust-lookahead-reference","policy_version":"0.1.0",
        "objective":"prior_free_worst_case_terminal_decision_loss_then_pareto_cost","chosen_policy":chosen,
        "prospective_outcomes":alternatives_json,"selected_plan":plan_json(&selected),"terminal_loss":selected.loss,
        "worst_case_resource_cost":selected.worst_cost,"resource_path_receipts":paths,"stopping_reason":reason,
        "abstention_reason":selected.abstention,"evidence_prefix_sha256":field(evidence,"evidence_prefix_sha256","evidence_prefix")?,
        "candidate_bundle_sha256":sha(bundle_bytes),"episode_manifest_sha256":sha(manifest_bytes),"action_offers_sha256":offers_digest,
        "cost_semantics":{"tool_calls":"one per selected offer","wall_time_seconds":"enforced by outer process timeout, not inferred from delay_steps"},
        "claim_ceiling":"fixture-only reference policy; not a production Symthaea researcher or scientific finding"}),
    )
}

pub fn evaluate_fixture_dir(directory: &Path) -> Result<Value, PolicyError> {
    let read = |name: &str| {
        fs::read(directory.join(name)).map_err(|e| err(format!("cannot read {name}: {e}")))
    };
    evaluate_fixture_bytes(
        &read("candidate_bundle.json")?,
        &read("episode_manifest.json")?,
        &read("research_state.json")?,
        &read("evidence_prefix.json")?,
        &read("source_manifest.json")?,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        let d = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/research/discovery-assurance/fixtures/branch-unlock-v1");
        let r = |n: &str| fs::read(d.join(n)).expect("fixture");
        (
            r("candidate_bundle.json"),
            r("episode_manifest.json"),
            r("research_state.json"),
            r("evidence_prefix.json"),
            r("source_manifest.json"),
        )
    }
    #[test]
    fn branch_lookahead_rejects_high_entropy_nuisance() {
        let f = fixture();
        let v = evaluate_fixture_bytes(&f.0, &f.1, &f.2, &f.3, &f.4).unwrap();
        let chosen = v["chosen_policy"].as_array().unwrap();
        assert!(chosen.iter().any(|action| action == "probe_branch"));
        assert_eq!(v["terminal_loss"], 0.0);
        let n = v["prospective_outcomes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|x| x["action_id"] == "probe_nuisance")
            .unwrap();
        assert_eq!(
            n["information_diagnostic"]["conditional_outcome_entropy_bits"],
            2.0
        );
        assert_eq!(n["information_diagnostic"]["mutual_information_bits"], 0.0);
    }
    #[test]
    fn contingent_followups_fit_componentwise_budget() {
        let f = fixture();
        let v = evaluate_fixture_bytes(&f.0, &f.1, &f.2, &f.3, &f.4).unwrap();
        let chosen = v["chosen_policy"].as_array().unwrap();
        assert!(chosen.iter().any(|action| action == "probe_branch"));
        assert!(chosen.iter().any(|action| action == "after_branch_0:resolve_0"));
        assert!(chosen.iter().any(|action| action == "after_branch_1:resolve_1"));
        assert_eq!(v["resource_path_receipts"].as_array().unwrap().len(), 4);
        for p in v["resource_path_receipts"].as_array().unwrap() {
            assert_eq!(p["action_ids"].as_array().unwrap().len(), 2);
            assert_eq!(p["resource_cost"]["compute"], 2);
            assert_eq!(p["resource_cost"]["experiments"], 2);
            assert_eq!(p["resource_cost"]["tool_calls"], 2);
        }
    }
    #[test]
    fn payload_mutation_is_rejected() {
        let f = fixture();
        let mut b: Value = serde_json::from_slice(&f.0).unwrap();
        b["action_offers"][0]["outcomes"][0]["possible_hypotheses"] = json!(["h00", "h01", "h10"]);
        let bytes = serde_json::to_vec(&b).unwrap();
        let m: Value = serde_json::from_slice(&f.1).unwrap();
        let mut m = m;
        m["candidate_bundle"]["sha256"] = json!(sha(&bytes));
        m["candidate_bundle"]["byte_length"] = json!(bytes.len());
        let r = evaluate_fixture_bytes(&bytes, &serde_json::to_vec(&m).unwrap(), &f.2, &f.3, &f.4);
        assert!(r.unwrap_err().to_string().contains("payload hash mismatch"));
    }
}
