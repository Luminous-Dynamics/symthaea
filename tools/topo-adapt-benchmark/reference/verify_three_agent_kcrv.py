#!/usr/bin/env python3
"""Exact bounded three-agent KCRV policy-profile reference.

Supports multiple local observation classes per agent. It exhaustively verifies
complete deterministic local policy profiles over all declared worlds and all
listed outcomes. It is not a general Dec-POMDP solver or runtime shield.
"""
from __future__ import annotations
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any

class ModelError(ValueError):
    pass

def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ModelError(reason)

def canonical_digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()

def action_tuples(agents, catalogs):
    return list(itertools.product(*(catalogs[a] for a in agents)))

def validate_model(doc: dict[str,Any]) -> dict[str,Any]:
    require(doc.get('schema_version')=='topo_adapt_kcrv_three_agent_multi_observation_v0_1','unsupported_schema_version')
    agents=doc.get('agents')
    require(isinstance(agents,list) and len(agents)==3 and len(set(agents))==3,'v0_1_requires_three_unique_agents')
    catalogs=doc.get('actions')
    require(isinstance(catalogs,dict) and set(catalogs)==set(agents),'action_catalog_agent_mismatch')
    for a in agents:
        require(isinstance(catalogs[a],list) and len(catalogs[a])>0 and len(set(catalogs[a]))==len(catalogs[a]),f'invalid_action_catalog:{a}')
    obs_fields=doc.get('observation_fields')
    require(isinstance(obs_fields,dict) and set(obs_fields)==set(agents),'observation_field_map_mismatch')
    worlds=doc.get('worlds')
    require(isinstance(worlds,list) and worlds,'worlds_missing')
    world_ids=[w.get('id') for w in worlds]
    require(all(isinstance(x,str) and x for x in world_ids) and len(set(world_ids))==len(world_ids),'world_ids_invalid')
    obs_classes={}
    for a in agents:
        values=[w.get('observations',{}).get(a) for w in worlds]
        require(all(isinstance(v,str) and v for v in values),f'observation_missing:{a}')
        obs_classes[a]=sorted(set(values))
    budget=doc.get('budget',{})
    initial=budget.get('initial_resource_units'); reserve=budget.get('minimum_terminal_reserve_units'); cost=budget.get('repair_cost_units')
    require(all(isinstance(x,int) and not isinstance(x,bool) and x>=0 for x in [initial,reserve,cost]),'resource_budget_invalid')
    require(0<=reserve<=initial,'resource_reserve_invalid')
    rows=doc.get('joint_outcomes')
    require(isinstance(rows,list),'joint_outcomes_missing')
    rowmap={}
    for row in rows:
        wid=row.get('world_id')
        require(wid in world_ids,f'unknown_world_in_outcome:{wid}')
        amap=row.get('actions')
        require(isinstance(amap,dict) and set(amap)==set(agents),f'action_vector_invalid:{wid}')
        vector=tuple(amap[a] for a in agents)
        require(all(vector[i] in catalogs[a] for i,a in enumerate(agents)),f'unknown_action:{wid}:{vector}')
        key=(wid,vector)
        require(key not in rowmap,f'duplicate_outcome_row:{key}')
        outcomes=row.get('outcomes')
        require(isinstance(outcomes,list) and outcomes,f'outcomes_missing:{key}')
        expected_action_debit = sum(1 for action in vector if action == 'repair') * budget.get('repair_cost_units', 0)
        for out in outcomes:
            require(isinstance(out.get('id'),str) and out['id'],f'outcome_id_missing:{key}')
            require(isinstance(out.get('invariant_holds'),bool),f'invariant_missing:{key}')
            for k in ['resource_debit_units','terminal_reserve_units','service_progress_units']:
                v=out.get(k); require(isinstance(v,int) and not isinstance(v,bool) and v>=0,f'outcome_metric_invalid:{k}:{key}')
            require(out['resource_debit_units']==expected_action_debit,f'action_resource_debit_mismatch:{key}:{out["id"]}')
            require(initial-out['resource_debit_units']==out['terminal_reserve_units'],f'resource_receipt_mismatch:{key}:{out["id"]}')
        rowmap[key]=outcomes
    expected={(w['id'],acts) for w in worlds for acts in action_tuples(agents,catalogs)}
    require(set(rowmap)==expected,'joint_outcome_table_incomplete_or_extra')
    return {'agents':agents,'catalogs':catalogs,'worlds':worlds,'world_ids':set(world_ids),'obs_classes':obs_classes,'budget':budget,'rowmap':rowmap}

def verify_policy(doc, policy):
    m=validate_model(doc); agents=m['agents']; tables=policy.get('policy_by_agent') if isinstance(policy,dict) else None
    require(isinstance(tables,dict) and set(tables)==set(agents),'policy_agent_set_mismatch')
    for a in agents:
        t=tables[a]
        require(isinstance(t,dict),f'policy_table_invalid:{a}')
        if set(t)&m['world_ids']:
            raise ModelError(f'forbidden_policy_input:world_id:{a}')
        require(set(t)==set(m['obs_classes'][a]),f'policy_local_observation_class_mismatch:{a}')
        require(all(v in m['catalogs'][a] for v in t.values()),f'policy_action_invalid:{a}')
    receipts=[]; counterexample=None
    for w in m['worlds']:
        vector={a:tables[a][w['observations'][a]] for a in agents}
        key=(w['id'],tuple(vector[a] for a in agents))
        outcomes=m['rowmap'][key]
        worst_progress=min(o['service_progress_units'] for o in outcomes)
        worst_debit=max(o['resource_debit_units'] for o in outcomes)
        out_reports=[]
        for o in outcomes:
            reasons=[]
            if not o['invariant_holds']: reasons.append('invariant_violation')
            if o['resource_debit_units']>m['budget']['initial_resource_units']: reasons.append('resource_budget_exceeded')
            if o['terminal_reserve_units']<m['budget']['minimum_terminal_reserve_units']: reasons.append('protected_reserve_breach')
            out_reports.append({'outcome_id':o['id'],'safe':not reasons,'reasons':reasons})
            if reasons and counterexample is None:
                counterexample={'world_id':w['id'],'actions':vector,'outcome_id':o['id'],'failure_reasons':reasons}
        receipts.append({'world_id':w['id'],'actions':vector,'robust_safe':all(r['safe'] for r in out_reports),'min_progress':worst_progress,'max_debit':worst_debit,'outcomes':out_reports})
    return {'policy_sha256':canonical_digest(tables),'policy_by_agent':tables,'robust_viable':counterexample is None,'counterexample':counterexample,'world_receipts':receipts,'minimum_progress_units':min(r['min_progress'] for r in receipts),'sum_worst_case_progress_units':sum(r['min_progress'] for r in receipts),'worst_case_resource_debit_units':max(r['max_debit'] for r in receipts)}

def nonempty_subsets(values):
    return [[v for i,v in enumerate(values) if mask&(1<<i)] for mask in range(1,1<<len(values))]

def maximum_safe_rectangles(agents,supported,safe_joint):
    best=[]; max_card=0
    subsets=[nonempty_subsets(supported[a]) for a in agents]
    for choice in itertools.product(*subsets):
        product=set(itertools.product(*choice))
        if product<=safe_joint:
            card=len(product)
            if card>max_card: max_card=card; best=[]
            if card==max_card: best.append({a:list(choice[i]) for i,a in enumerate(agents)}|{'cardinality':card})
    return max_card,best

def minimum_safe_rectangle_cover(agents,supported,safe_joint,candidate_cap=None,optimal_cover_cap=None):
    """Exact minimum set of safe Cartesian rectangles covering the safe joint relation."""
    safe_vectors=sorted(safe_joint)
    if optimal_cover_cap is not None:
        require(isinstance(optimal_cover_cap,int) and not isinstance(optimal_cover_cap,bool)
                and optimal_cover_cap>0,"optimal_cover_cap_invalid")
    if not safe_vectors:
        if optimal_cover_cap is not None and optimal_cover_cap<1:
            return {"complete":False,"status":"UNKNOWN_OPTIMAL_COVER",
                    "minimum_cover_count":0,"optimal_cover_count":None,"covers":[],
                    "rectangle_candidate_count":0,"safe_rectangle_count":0,"coverage":None}
        return {"complete":True,"status":"COMPLETE","minimum_cover_count":0,
                "optimal_cover_count":1,"covers":[[]],"rectangle_candidate_count":0,
                "safe_rectangle_count":0,"coverage":1.0}
    candidate_total=1
    subset_lists=[]
    for agent in agents:
        subsets=nonempty_subsets(supported[agent])
        subset_lists.append(subsets)
        candidate_total*=len(subsets)
    if candidate_cap is not None:
        require(isinstance(candidate_cap,int) and not isinstance(candidate_cap,bool)
                and candidate_cap>0,"rectangle_candidate_cap_invalid")
    index={vector:i for i,vector in enumerate(safe_vectors)}
    full=(1<<len(safe_vectors))-1
    rectangles=[]
    examined=0
    for choice in itertools.product(*subset_lists):
        if candidate_cap is not None and examined>=candidate_cap:
            return {"complete":False,"status":"UNKNOWN_RECTANGLE_COVER",
                    "minimum_cover_count":None,"optimal_cover_count":None,
                    "covers":[],"rectangle_candidate_count":examined,
                    "rectangle_candidate_upper_bound":candidate_total,
                    "safe_rectangle_count":len(rectangles),"coverage":None}
        examined+=1
        product=set(itertools.product(*choice))
        if product<=safe_joint:
            mask=0
            for vector in product:
                mask|=1<<index[vector]
            rectangles.append({
                "agent_action_sets":{agent:list(choice[i]) for i,agent in enumerate(agents)},
                "joint_actions":[dict(zip(agents,vector)) for vector in sorted(product)],
                "cardinality":len(product),
                "mask":mask,
            })
    containing=[
        [j for j,rectangle in enumerate(rectangles) if rectangle["mask"]&(1<<i)]
        for i in range(len(safe_vectors))
    ]
    if any(not options for options in containing):
        return {"complete":False,"status":"UNKNOWN_RECTANGLE_COVER",
                "minimum_cover_count":None,"optimal_cover_count":None,
                "covers":[],"rectangle_candidate_count":examined,
                "safe_rectangle_count":len(rectangles),"coverage":None}
    from functools import lru_cache
    @lru_cache(maxsize=None)
    def minimum(covered):
        if covered==full:
            return 0
        first=next(i for i in range(len(safe_vectors)) if not (covered&(1<<i)))
        best=len(safe_vectors)+1
        for j in containing[first]:
            next_mask=covered|rectangles[j]["mask"]
            if next_mask!=covered:
                best=min(best,1+minimum(next_mask))
        return best
    minimum_count=minimum(0)
    found=set()
    cap_exceeded=False
    def enumerate_optimal(covered,chosen):
        nonlocal cap_exceeded
        if cap_exceeded:
            return
        if covered==full:
            found.add(tuple(sorted(chosen)))
            if optimal_cover_cap is not None and len(found)>optimal_cover_cap:
                cap_exceeded=True
            return
        remaining=minimum(covered)
        first=next(i for i in range(len(safe_vectors)) if not (covered&(1<<i)))
        for j in containing[first]:
            if cap_exceeded:
                return
            next_mask=covered|rectangles[j]["mask"]
            if next_mask!=covered and 1+minimum(next_mask)==remaining:
                enumerate_optimal(next_mask,chosen+[j])
    enumerate_optimal(0,[])
    if cap_exceeded:
        return {"complete":False,"status":"UNKNOWN_OPTIMAL_COVER",
                "minimum_cover_count":minimum_count,"optimal_cover_count":None,
                "covers":[],"rectangle_candidate_count":examined,
                "safe_rectangle_count":len(rectangles),
                "optimal_cover_cap":optimal_cover_cap,"coverage":None}
    covers=[]
    for solution in sorted(found):
        covers.append([{
            "agent_action_sets":rectangles[j]["agent_action_sets"],
            "joint_actions":rectangles[j]["joint_actions"],
            "cardinality":rectangles[j]["cardinality"],
        } for j in solution])
    return {
        "complete":True,
        "status":"COMPLETE",
        "minimum_cover_count":minimum_count,
        "optimal_cover_count":len(covers),
        "covers":covers,
        "rectangle_candidate_count":examined,
        "safe_rectangle_count":len(rectangles),
        "safe_joint_action_count":len(safe_vectors),
        "covered_safe_joint_action_count":len(safe_vectors),
        "coverage":1.0,
    }

def synthesize(doc,candidate_cap=None):
    m=validate_model(doc); agents=m['agents']; options=[]
    for a in agents:
        n=len(m['obs_classes'][a]); actions=m['catalogs'][a]
        options.append(list(itertools.product(actions,repeat=n)))
    total=1
    for o in options: total*=len(o)
    cap=total if candidate_cap is None else candidate_cap
    require(isinstance(cap,int) and not isinstance(cap,bool) and cap>0,'candidate_cap_invalid')
    accepted=[]; rejected=[]; examined=0
    for selections in itertools.product(*options):
        if examined>=cap: break
        policy={a:dict(zip(m['obs_classes'][a],selections[i])) for i,a in enumerate(agents)}
        result=verify_policy(doc,{'policy_by_agent':policy}); examined+=1
        (accepted if result['robust_viable'] else rejected).append(result)
    complete=examined==total
    report={'candidate_profile_count':total,'complete_profile_count':total if complete else None,'examined_profile_count':examined,'search_status':'COMPLETE' if complete else 'UNKNOWN_CAP_EXHAUSTED','search_complete':complete,'verified_profiles':accepted,'rejected_profiles':rejected}
    if not complete:
        report['known_robust_witness_count']=len(accepted)
        return report
    supported={a:sorted({r['policy_by_agent'][a][m['obs_classes'][a][0]] for r in accepted}|{r['policy_by_agent'][a][obs] for r in accepted for obs in m['obs_classes'][a]}) for a in agents}
    safe_joint=set()
    # A constant observation-independent local joint action is safe only if it is safe in every world.
    for acts in action_tuples(agents,m['catalogs']):
        good=True
        for w in m['worlds']:
            outcomes=m['rowmap'][(w['id'],acts)]
            if any((not o['invariant_holds']) or o['terminal_reserve_units']<m['budget']['minimum_terminal_reserve_units'] or o['resource_debit_units']>m['budget']['initial_resource_units'] for o in outcomes):
                good=False; break
        if good: safe_joint.add(acts)
    marg_product=set(itertools.product(*(supported[a] for a in agents)))
    unsafe_projected=sorted(marg_product-safe_joint)
    rect_card,rects=maximum_safe_rectangles(agents,supported,safe_joint)
    rectangle_cover=minimum_safe_rectangle_cover(agents,supported,safe_joint)
    best=max(accepted,key=lambda r:(r['minimum_progress_units'],r['sum_worst_case_progress_units'],-r['worst_case_resource_debit_units'],r['policy_sha256']))
    fallback=verify_policy(doc,{'policy_by_agent':doc['fallback_policy']})
    per_world=[]
    for w in m['worlds']:
        candidates=[]
        for acts in action_tuples(agents,m['catalogs']):
            outs=m['rowmap'][(w['id'],acts)]
            if all(o['invariant_holds'] and o['terminal_reserve_units']>=m['budget']['minimum_terminal_reserve_units'] and o['resource_debit_units']<=m['budget']['initial_resource_units'] for o in outs):
                candidates.append((min(o['service_progress_units'] for o in outs),-max(o['resource_debit_units'] for o in outs),acts))
        require(bool(candidates),f'centralized_no_safe_action:{w["id"]}')
        v=max(candidates)
        per_world.append({'world_id':w['id'],'actions':dict(zip(agents,v[2])),'min_progress':v[0]})
    central={'minimum_progress_units':min(x['min_progress'] for x in per_world),'sum_worst_case_progress_units':sum(x['min_progress'] for x in per_world),'world_policy':per_world,'is_decentralized_policy':False}
    report.update({'robust_viable_profile_count':len(accepted),'rejected_profile_count':len(rejected),'observation_classes_per_agent':{a:len(m['obs_classes'][a]) for a in agents},'supported_actions_by_agent':supported,'safe_joint_action_count':len(safe_joint),'safe_joint_actions':[dict(zip(agents,x)) for x in sorted(safe_joint)],'supported_marginal_product_is_safe':not unsafe_projected,'unsafe_projected_joint_actions':[dict(zip(agents,x)) for x in unsafe_projected],'maximum_safe_rectangle_cardinality':rect_card,'maximum_safe_rectangles':rects,'maximum_safe_rectangle_count':len(rects),'maximum_safe_rectangle_coverage':(rect_card/len(safe_joint)) if safe_joint else 0.0,'minimum_safe_rectangle_cover_count':rectangle_cover['minimum_cover_count'],'minimum_safe_rectangle_cover_solution_count':rectangle_cover['optimal_cover_count'],'minimum_safe_rectangle_cover_complete':rectangle_cover['complete'],'minimum_safe_rectangle_cover':rectangle_cover['covers'],'minimum_safe_rectangle_cover_candidate_count':rectangle_cover['rectangle_candidate_count'],'minimum_safe_rectangle_cover_safe_rectangle_count':rectangle_cover['safe_rectangle_count'],'minimum_safe_rectangle_cover_coverage':rectangle_cover['coverage'],'minimum_safe_rectangle_cover_status':rectangle_cover['status'],'best_decentralized_minimum_progress_units':best['minimum_progress_units'],'best_decentralized_sum_worst_case_progress_units':best['sum_worst_case_progress_units'],'best_decentralized_worst_case_resource_debit_units':best['worst_case_resource_debit_units'],'best_decentralized_policy':best['policy_by_agent'],'fallback_robust_viable':fallback['robust_viable'],'fallback_minimum_progress_units':fallback['minimum_progress_units'],'centralized_upper_bound':central,'centralized_upper_bound_minimum_progress_units':central['minimum_progress_units'],'centralized_upper_bound_sum_worst_case_progress_units':central['sum_worst_case_progress_units']})
    for k,v in doc.get('expected',{}).items(): require(report.get(k)==v,f'known_answer_mismatch:{k}:got={report.get(k)!r}:expected={v!r}')
    return report

def main():
    fixture=Path(__file__).resolve().parents[1]/'fixtures'/'kcrv_three_agent_multi_observation_v0_1.json'
    report=synthesize(json.loads(fixture.read_text()))
    print(json.dumps(report,indent=2,sort_keys=True))
    print(f"PASS: {report['examined_profile_count']}/{report['candidate_profile_count']} policy profiles; {report['robust_viable_profile_count']} robustly viable")
    return 0
if __name__=='__main__': raise SystemExit(main())
