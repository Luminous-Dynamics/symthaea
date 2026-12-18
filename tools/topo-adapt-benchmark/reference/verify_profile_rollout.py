#!/usr/bin/env python3
"""Verify safety across every subset of agents installing a new local policy.

A final profile and the fallback can each be safe while a mixed installation
is unsafe. This checker enumerates all subsets and does not assume atomic
activation, simultaneous clocks, or consensus.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
from verify_three_agent_kcrv import ModelError, canonical_digest, validate_model, verify_policy

class RolloutError(ValueError):
    pass

def require(ok: bool, reason: str) -> None:
    if not ok:
        raise RolloutError(reason)

def verify_rollout(model: dict[str,Any], rollout: dict[str,Any], candidate_cap: int|None=None) -> dict[str,Any]:
    parsed=validate_model(model)
    require(rollout.get('schema_version')=='topo_adapt_profile_rollout_known_answers_v0_1','unsupported_rollout_schema')
    binding=rollout.get('model_binding',{})
    require(binding.get('model_sha256')==canonical_digest(model),'model_digest_mismatch')
    require(binding.get('schema_version')==model.get('schema_version'),'model_schema_binding_mismatch')
    agents=parsed['agents']
    candidate=rollout.get('candidate_profile',{})
    fallback=rollout.get('fallback_profile',{})
    for name,profile in [('candidate',candidate),('fallback',fallback)]:
        require(isinstance(profile.get('version'),str) and profile['version'],f'{name}_version_missing')
        require(isinstance(profile.get('policy_by_agent'),dict),f'{name}_policy_missing')
        require(profile.get('policy_sha256')==canonical_digest(profile['policy_by_agent']),f'{name}_profile_digest_mismatch')
    candidate_result=verify_policy(model,{'policy_by_agent':candidate['policy_by_agent']})
    fallback_result=verify_policy(model,{'policy_by_agent':fallback['policy_by_agent']})
    total=1<<len(agents)
    cap=total if candidate_cap is None else candidate_cap
    require(isinstance(cap,int) and not isinstance(cap,bool) and cap>0,'candidate_cap_invalid')
    checked=[]
    for mask in range(min(total,cap)):
        active=[agent for index,agent in enumerate(agents) if mask&(1<<index)]
        mixed={agent:(candidate['policy_by_agent'][agent] if agent in active else fallback['policy_by_agent'][agent]) for agent in agents}
        report=verify_policy(model,{'policy_by_agent':mixed})
        checked.append({'subset_mask':mask,'active_agents':active,'mixed_policy_sha256':report['policy_sha256'],'robust_viable':report['robust_viable'],'minimum_progress_units':report['minimum_progress_units'],'counterexample':report['counterexample']})
    complete=len(checked)==total
    result={'candidate_version':candidate['version'],'fallback_version':fallback['version'],'model_sha256':binding['model_sha256'],'candidate_profile_sha256':candidate['policy_sha256'],'fallback_profile_sha256':fallback['policy_sha256'],'candidate_robust_viable':candidate_result['robust_viable'],'fallback_robust_viable':fallback_result['robust_viable'],'installation_subset_count':total,'checked_subset_count':len(checked),'search_status':'COMPLETE' if complete else 'UNKNOWN_ROLLOUT','rollout_closed':(complete and candidate_result['robust_viable'] and fallback_result['robust_viable'] and all(x['robust_viable'] for x in checked)) if complete else None,'safe_subset_count':sum(1 for x in checked if x['robust_viable']),'unsafe_subset_count':sum(1 for x in checked if not x['robust_viable']),'rollout_coverage':(sum(1 for x in checked if x['robust_viable'])/total) if complete else None,'candidate_minimum_progress_units':candidate_result['minimum_progress_units'],'fallback_minimum_progress_units':fallback_result['minimum_progress_units'],'subset_receipts':checked}
    if complete:
        for key,value in rollout.get('expected',{}).items():
            require(result.get(key)==value,f'known_answer_mismatch:{key}:got={result.get(key)!r}:expected={value!r}')
    return result

def main():
    root=Path(__file__).resolve().parents[1]
    model=json.loads((root/'fixtures'/'kcrv_three_agent_multi_observation_v0_1.json').read_text())
    rollout=json.loads((root/'fixtures'/'profile_rollout_known_answers_v0_1.json').read_text())
    report=verify_rollout(model,rollout)
    print(json.dumps(report,indent=2,sort_keys=True))
    print(f"PASS: {report['checked_subset_count']}/{report['installation_subset_count']} rollout subsets checked; rollout_closed={report['rollout_closed']}")
    return 0
if __name__=='__main__': raise SystemExit(main())
