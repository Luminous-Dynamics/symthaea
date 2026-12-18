#!/usr/bin/env python3
"""Synthetic deterministic pilot for risk-budgeted frame-operator selection.

Each of three sequential handoffs offers coarse/balanced/verified kernels over
(success destination, raw duration) plus absorbing failure. The predicted law
and its true perturbation differ by exactly the declared per-edge TV epsilon.
The planner enumerates all 27 operator sequences and chooses the largest
certified lower bound on deadline success subject to compute and TV budgets.

This is a proof-of-mechanics fixture: operator errors and compute costs are
known constants, not learned estimates or measured runtime values.
"""
from __future__ import annotations
import itertools, json
from pathlib import Path

OPTIONS = {
    "coarse": {"cost": 1, "epsilon": .080,
                "stages": [(.72,.24),(.70,.25),(.60,.28)]},
    "balanced": {"cost": 2, "epsilon": .025,
                  "stages": [(.58,.35),(.60,.32),(.65,.26)]},
    "verified": {"cost": 4, "epsilon": .005,
                  "stages": [(.55,.35),(.58,.32),(.62,.28)]},
}
DEADLINE = 5
ERROR_BUDGET = .080
COMPUTE_BUDGET = 8


def one_stage_outcomes(mode, stage_ix, truth=False):
    """Categorical outcome law: quick, slow, or absorbing failure."""
    option = OPTIONS[mode]
    p1, p2 = option["stages"][stage_ix]
    if truth:
        p2 -= option["epsilon"]
    fail = 1.0 - p1 - p2
    if min(p1, p2, fail) < -1e-12:
        raise AssertionError("invalid categorical row")
    return ((1, p1), (2, p2), (None, fail))


def stage_tv_error(mode, stage_ix):
    predicted = dict(one_stage_outcomes(mode, stage_ix, truth=False))
    actual = dict(one_stage_outcomes(mode, stage_ix, truth=True))
    return .5 * sum(abs(predicted.get(k, 0.0)-actual.get(k, 0.0))
                    for k in set(predicted)|set(actual))


def compose_full_outcome_law(modes, truth=False):
    """Return law over (success/fail, cumulative raw duration)."""
    law = {(True, 0): 1.0}
    for stage_ix, mode in enumerate(modes):
        next_law = {}
        outcomes = one_stage_outcomes(mode, stage_ix, truth=truth)
        for (alive, elapsed), mass in law.items():
            if not alive:
                next_law[(False, elapsed)] = next_law.get((False, elapsed), 0.0)+mass
                continue
            for duration, probability in outcomes:
                key = (False, elapsed) if duration is None else (True, elapsed+duration)
                next_law[key] = next_law.get(key, 0.0)+mass*probability
        law = next_law
    return law


def deadline_success_probability(law):
    return sum(p for (success, elapsed), p in law.items()
               if success and elapsed <= DEADLINE)


def total_variation(left, right):
    keys=set(left)|set(right)
    return .5*sum(abs(left.get(k,0.0)-right.get(k,0.0)) for k in keys)


def evaluate(modes):
    predicted_law=compose_full_outcome_law(modes,truth=False)
    true_law=compose_full_outcome_law(modes,truth=True)
    predicted=deadline_success_probability(predicted_law)
    actual=deadline_success_probability(true_law)
    per_edge_errors=[stage_tv_error(mode,i) for i,mode in enumerate(modes)]
    error_sum=sum(per_edge_errors)
    cost=sum(OPTIONS[mode]["cost"] for mode in modes)
    lcb=max(0.0,predicted-error_sum)
    path_tv=total_variation(predicted_law,true_law)
    return {
        "modes":list(modes),
        "predicted_success_by_deadline":predicted,
        "true_success_by_deadline":actual,
        "per_edge_tv_errors":per_edge_errors,
        "sum_tv_error_budget":error_sum,
        "certified_lower_bound":lcb,
        "compute_cost":cost,
        "full_outcome_law_tv":path_tv,
        "union_bound_holds":path_tv <= min(1.0,error_sum)+1e-12,
        "deadline_lower_bound_holds":actual+1e-12>=lcb,
        "bound_slack":actual-lcb,
    }



def extend_label(label, mode, stage_ix):
    """Compose one option into a label carrying its full success-time PMF."""
    option=OPTIONS[mode]
    p1,p2=option["stages"][stage_ix]
    pmf={}
    for elapsed,mass in label["pmf"].items():
        pmf[elapsed+1]=pmf.get(elapsed+1,0.0)+mass*p1
        pmf[elapsed+2]=pmf.get(elapsed+2,0.0)+mass*p2
    return {
        "modes":label["modes"]+(mode,),
        "cost":label["cost"]+option["cost"],
        "epsilon":label["epsilon"]+option["epsilon"],
        "pmf":pmf,
    }


def cdf_vector(label, max_time):
    running=0.0
    out=[]
    for time in range(max_time+1):
        running+=label["pmf"].get(time,0.0)
        out.append(running)
    return out


def pareto_prune(labels, max_time, tol=1e-12):
    """Prune labels dominated in cost, error and every horizon CDF."""
    cdfs=[cdf_vector(item,max_time) for item in labels]
    keep=[]
    for i,item in enumerate(labels):
        dominated=False
        for j,other in enumerate(labels):
            if i==j:
                continue
            if (other["cost"]<=item["cost"]
                and other["epsilon"]<=item["epsilon"]+tol
                and all(a>=b-tol for a,b in zip(cdfs[j],cdfs[i]))
                and (other["cost"]<item["cost"]
                     or other["epsilon"]<item["epsilon"]-tol
                     or any(a>b+tol for a,b in zip(cdfs[j],cdfs[i])))):
                dominated=True
                break
        if not dominated:
            keep.append(item)
    return keep


def pareto_dynamic_program(stage_count=3):
    """Exact label-setting DP for all deadline CDFs in this finite option set."""
    labels=[{"modes":tuple(),"cost":0,"epsilon":0.0,"pmf":{0:1.0}}]
    layer_sizes=[]
    for stage_ix in range(stage_count):
        expanded=[extend_label(label,mode,stage_ix) for label in labels
                  for mode in OPTIONS]
        labels=pareto_prune(expanded,2*(stage_ix+1))
        layer_sizes.append({"stage":stage_ix+1,
                            "expanded":len(expanded),
                            "retained":len(labels)})
    finalists=[]
    for label in labels:
        predicted=sum(p for t,p in label["pmf"].items() if t<=DEADLINE)
        finalists.append({**label,
            "predicted_success_by_deadline":predicted,
            "certified_lower_bound":max(0.0,predicted-label["epsilon"])})
    feasible=[x for x in finalists if x["cost"]<=COMPUTE_BUDGET
              and x["epsilon"]<=ERROR_BUDGET+1e-12]
    selected=max(feasible,key=lambda x:(x["certified_lower_bound"],-x["cost"]))
    return selected,layer_sizes,len(labels)


def run():
    candidates=[evaluate(combo) for combo in itertools.product(OPTIONS,repeat=3)]
    risk_neutral=max(candidates,key=lambda x:
        x["predicted_success_by_deadline"]-.006*x["compute_cost"])
    feasible=[x for x in candidates
              if x["sum_tv_error_budget"]<=ERROR_BUDGET+1e-12
              and x["compute_cost"]<=COMPUTE_BUDGET]
    if not feasible: raise AssertionError("risk-budgeted feasible set is empty")
    risk_budgeted=max(feasible,key=lambda x:
        (x["certified_lower_bound"],-x["compute_cost"]))
    coarse=evaluate(("coarse","coarse","coarse"))
    verified=evaluate(("verified","verified","verified"))
    dp_selected,dp_layers,dp_final_labels=pareto_dynamic_program()
    if tuple(dp_selected["modes"]) != tuple(risk_budgeted["modes"]):
        raise AssertionError("Pareto DP did not match exhaustive risk-budgeted selector")
    for item in candidates:
        if not item["union_bound_holds"] or not item["deadline_lower_bound_holds"]:
            raise AssertionError(item)
    sensitivity=[]
    for error_budget in (.015,.03,.055,.08,.12,.20):
        for compute_budget in (4,6,8,10,12):
            allowed=[x for x in candidates
                     if x["sum_tv_error_budget"]<=error_budget+1e-12
                     and x["compute_cost"]<=compute_budget]
            best=max(allowed,key=lambda x:(x["certified_lower_bound"],-x["compute_cost"])) if allowed else None
            sensitivity.append({
                "tv_error_budget":error_budget,
                "compute_budget":compute_budget,
                "feasible_count":len(allowed),
                "selected_modes":best["modes"] if best else None,
                "certified_lower_bound":best["certified_lower_bound"] if best else None,
                "compute_cost":best["compute_cost"] if best else None,
            })
    frontier=[]
    for item in candidates:
        dominated=any(
            other["certified_lower_bound"]>=item["certified_lower_bound"]-1e-12
            and other["compute_cost"]<=item["compute_cost"]
            and other["sum_tv_error_budget"]<=item["sum_tv_error_budget"]+1e-12
            and (other["certified_lower_bound"]>item["certified_lower_bound"]+1e-12
                 or other["compute_cost"]<item["compute_cost"]
                 or other["sum_tv_error_budget"]<item["sum_tv_error_budget"]-1e-12)
            for other in candidates
        )
        if not dominated:
            frontier.append({"modes":item["modes"],
                             "lower_bound":item["certified_lower_bound"],
                             "compute_cost":item["compute_cost"],
                             "tv_budget":item["sum_tv_error_budget"]})
    return {
        "deadline":DEADLINE,
        "tv_error_budget":ERROR_BUDGET,
        "compute_budget":COMPUTE_BUDGET,
        "candidate_count":len(candidates),
        "feasible_candidate_count":len(feasible),
        "risk_neutral":risk_neutral,
        "risk_budgeted":risk_budgeted,
        "coarse_only":coarse,
        "verified_all_stages":verified,
        "pareto_dynamic_program":{
            "selected_modes":list(dp_selected["modes"]),
            "certified_lower_bound":dp_selected["certified_lower_bound"],
            "compute_cost":dp_selected["cost"],
            "error_budget":dp_selected["epsilon"],
            "layer_sizes":dp_layers,
            "final_pareto_labels":dp_final_labels,
            "matches_exhaustive_selector":True,
        },
        "pareto_frontier":frontier,
        "budget_sensitivity":sensitivity,
        "all_27_full_law_tv_bounds_hold":all(x["union_bound_holds"] for x in candidates),
        "all_27_deadline_lower_bounds_hold":all(x["deadline_lower_bound_holds"] for x in candidates),
        "note":"Synthetic deterministic screening only. Each true per-edge kernel is an adversarial TV perturbation of its predicted kernel by the declared epsilon. Costs and certificates are declared fixtures, not learned estimates or measured runtime.",
    }


def main():
    result=run()
    out=Path("risk-budgeted-frame-selection.json")
    out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
