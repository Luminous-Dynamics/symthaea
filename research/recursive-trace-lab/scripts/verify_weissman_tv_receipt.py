#!/usr/bin/env python3
"""Verify family-wise Weissman TV confidence receipts for finite-alphabet rows."""
from __future__ import annotations
import argparse, hashlib, json, math
from pathlib import Path

VERSION="rtl.weissman_tv_receipt.v1"
SCOPE="uniform_all_reachable_source_rows"
SAMPLING="conditionally_iid_transition_draws_given_source_state"

class ReceiptError(ValueError): pass

def need(ok,message):
    if not ok: raise ReceiptError(message)

def scope_digest(ids):
    return hashlib.sha256(("rtl-source-scope-v1\n"+"\n".join(sorted(ids))+"\n").encode()).hexdigest()

def radius(n,k,family_size,alpha):
    need(n>0 and k>=2 and family_size>0 and 0<alpha<1,"invalid Weissman parameters")
    log_term=math.log((2**k-2)*family_size/alpha)
    # TV is half the empirical L1 deviation. Add an outward numerical guard.
    return min(1.0,math.nextafter(0.5*math.sqrt((2/n)*log_term)+1e-12,math.inf))

def verify(data,raw,sha,pair,scope,family,candidates,selected,alpha,family_size,declared):
    need(hashlib.sha256(raw).hexdigest()==sha,"receipt SHA-256 mismatch")
    need(data.get("version")==VERSION,"unsupported receipt version")
    need(data.get("metric")=="total_variation","metric must be total_variation")
    need(data.get("scope_mode")==SCOPE,"scope must cover every reachable source row")
    need(data.get("sampling_assumption")==SAMPLING,"Weissman bound requires conditionally i.i.d. transition draws given each source row")
    need(data.get("pair_digest")==pair,"operator-pair digest mismatch")
    need(data.get("selected_pair_digest")==selected==pair,"selected pair is not covered by family receipt")
    need(data.get("candidate_set_digest")==candidates,"candidate-set digest mismatch")
    need(data.get("family_id")==family,"confidence family ID mismatch")
    need(math.isclose(float(data.get("family_alpha",-1)),float(alpha),rel_tol=0,abs_tol=1e-15),"family alpha mismatch")
    need(data.get("family_size")==family_size and family_size>0,"family size mismatch")
    ids=data.get("source_state_ids")
    need(isinstance(ids,list) and ids and all(isinstance(x,str) and x for x in ids),"invalid source manifest")
    need(len(ids)==len(set(ids)),"duplicate source-state ID")
    need(family_size>=len(ids),"family size must cover at least every source row in the selected operator")
    need(scope_digest(ids)==scope and data.get("source_scope_digest")==scope,"source-scope digest mismatch")
    outcomes=data.get("outcome_ids")
    need(isinstance(outcomes,list) and len(outcomes)>=2 and len(outcomes)==len(set(outcomes)) and "NEVER" in outcomes,
         "outcome alphabet must be unique and include NEVER")
    rows=data.get("rows")
    need(isinstance(rows,list) and len(rows)==len(ids),"sample rows do not cover manifest")
    seen={}; worst=0.0
    for row in rows:
        need(isinstance(row,dict),"sample row must be an object")
        state=row.get("source_state"); counts=row.get("counts")
        need(state in ids and state not in seen,"missing, duplicate, or out-of-scope source row")
        need(isinstance(counts,dict) and set(counts)==set(outcomes),f"{state}: counts must cover full outcome alphabet")
        values=list(counts.values())
        need(all(isinstance(v,int) and not isinstance(v,bool) and v>=0 for v in values),f"{state}: counts must be nonnegative integers")
        n=sum(values); need(n>0,f"{state}: no samples")
        r=radius(n,len(outcomes),family_size,float(alpha)); seen[state]=n; worst=max(worst,r)
    need(set(seen)==set(ids),"sample rows do not exactly cover manifest")
    cap=float(declared); need(0<=cap<=1,"declared radius must lie in [0,1]")
    need(worst<=cap+1e-15,f"required radius {worst:.12g} exceeds declared {cap:.12g}")
    return {"status":"PASS","family_id":family,"family_size":family_size,"family_alpha":alpha,
      "source_rows":len(ids),"outcome_count":len(outcomes),"row_sample_counts":seen,
      "required_uniform_tv_radius":worst,"declared_radius":cap}

def fixture():
    ids=["source-a","source-b","source-c"]
    return {"version":VERSION,"metric":"total_variation","scope_mode":SCOPE,"sampling_assumption":SAMPLING,
      "pair_digest":"pair-123","selected_pair_digest":"pair-123","candidate_set_digest":"candidate-set-123",
      "family_id":"family-123","family_alpha":"0.05","family_size":9,"source_scope_digest":scope_digest(ids),
      "source_state_ids":ids,"outcome_ids":["GOAL@1","FAIL@2","NEVER"],"rows":[
       {"source_state":"source-a","counts":{"GOAL@1":120,"FAIL@2":200,"NEVER":80}},
       {"source_state":"source-b","counts":{"GOAL@1":90,"FAIL@2":250,"NEVER":60}},
       {"source_state":"source-c","counts":{"GOAL@1":150,"FAIL@2":150,"NEVER":100}}]}

def self_test():
    good=fixture()
    def call(obj,**kw):
        raw=json.dumps(obj,sort_keys=True,separators=(",",":")).encode()
        args=dict(sha=hashlib.sha256(raw).hexdigest(),pair="pair-123",scope=good["source_scope_digest"],
          family="family-123",candidates="candidate-set-123",selected="pair-123",alpha="0.05",family_size=9,declared="0.094")
        args.update(kw); return verify(obj,raw,**args)
    out=call(good); need(out["required_uniform_tv_radius"]<=.094,"understated positive fixture radius")
    print(f"PASS simultaneous Weissman TV radius {out['required_uniform_tv_radius']:.6f} <= 0.094")
    tests=[
      ("wrong-pair",lambda x:x.update(pair_digest="wrong"),{},"operator-pair"),
      ("non-iid-sampling",lambda x:x.update(sampling_assumption="adaptive_uncontrolled"),{},"conditionally i.i.d."),
      ("wrong-candidate-set",lambda x:x.update(candidate_set_digest="wrong"),{},"candidate-set"),
      ("wrong-family-alpha",lambda x:x.update(family_alpha="0.01"),{},"family alpha"),
      ("wrong-family-size",lambda x:x.update(family_size=8),{},"family size"),
      ("family-smaller-than-rows",lambda x:x.update(family_size=2),{"family_size":2},"cover at least"),
      ("incomplete-rows",lambda x:x["rows"].pop(),{},"sample rows do not cover"),
      ("understated-radius",lambda x:None,{"declared":"0.05"},"exceeds declared"),
      ("missing-NEVER",lambda x:x.update(outcome_ids=["GOAL@1","FAIL@2"]),{},"include NEVER"),
      ("stale-source-manifest",lambda x:x.update(source_scope_digest="bad"),{},"source-scope digest")]
    for name,mutate,kwargs,fragment in tests:
        obj=json.loads(json.dumps(good)); mutate(obj)
        try: call(obj,**kwargs)
        except ReceiptError as exc: need(fragment in str(exc),f"{name}: wrong rejection: {exc}")
        else: raise AssertionError(f"accepted invalid receipt: {name}")
        print("PASS reject "+name)
    print(f"PASS {len(tests)} negative controls")

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--receipt",type=Path)
    p.add_argument("--expected-sha256"); p.add_argument("--expected-pair-digest"); p.add_argument("--expected-source-scope-digest")
    p.add_argument("--expected-family-id"); p.add_argument("--expected-candidate-set-digest"); p.add_argument("--expected-selected-pair-digest")
    p.add_argument("--expected-alpha"); p.add_argument("--expected-family-size",type=int); p.add_argument("--declared-radius")
    a=p.parse_args()
    if not a.receipt: self_test(); return
    required=[a.expected_sha256,a.expected_pair_digest,a.expected_source_scope_digest,a.expected_family_id,
      a.expected_candidate_set_digest,a.expected_selected_pair_digest,a.expected_alpha,a.expected_family_size,a.declared_radius]
    need(all(x is not None for x in required),"all expected digests/family fields/radius are required")
    raw=a.receipt.read_bytes()
    result=verify(json.loads(raw),raw,a.expected_sha256,a.expected_pair_digest,a.expected_source_scope_digest,
      a.expected_family_id,a.expected_candidate_set_digest,a.expected_selected_pair_digest,a.expected_alpha,a.expected_family_size,a.declared_radius)
    print(json.dumps(result,indent=2))

if __name__=="__main__": main()
