#!/usr/bin/env python3
"""Derive a finite Markov kernel's positive-support reachable source-state manifest."""
from __future__ import annotations
import argparse, hashlib, json
from collections import deque
from fractions import Fraction as F
from pathlib import Path

VERSION="rtl.reachable_kernel_manifest.v1"

class ManifestError(ValueError): pass

def need(ok,msg):
    if not ok: raise ManifestError(msg)

def q(value,field):
    try: return F(str(value))
    except (ValueError,TypeError,ZeroDivisionError) as exc:
        raise ManifestError(f"{field}: invalid rational probability") from exc

def scope_digest(ids):
    return hashlib.sha256(("rtl-source-scope-v1\n"+"\n".join(sorted(ids))+"\n").encode()).hexdigest()

def kernel_digest(states,initials,rows):
    row_map={}
    for row in rows:
        trans={x["next_state"]:str(q(x["probability"],"transition")) for x in row["transitions"]}
        row_map[row["source_state"]]=dict(sorted(trans.items()))
    payload={"schema":"rtl.finite_transition_kernel.v1","state_ids":sorted(states),
      "initial_state_ids":sorted(initials),"rows":{s:row_map[s] for s in sorted(row_map)}}
    raw=json.dumps(payload,sort_keys=True,separators=(",",":")).encode()
    return hashlib.sha256(b"rtl-finite-kernel-v1\n"+raw).hexdigest()

def verify(obj,raw,expected_sha,expected_kernel,expected_scope,declared=None,superset=False):
    need(hashlib.sha256(raw).hexdigest()==expected_sha,"manifest SHA-256 mismatch")
    need(obj.get("version")==VERSION,"unsupported manifest version")
    states,initials,rows=obj.get("state_ids"),obj.get("initial_state_ids"),obj.get("rows")
    need(isinstance(states,list) and states and all(isinstance(s,str) and s for s in states),"invalid state_ids")
    need(len(states)==len(set(states)),"duplicate state ID")
    universe=set(states)
    need(isinstance(initials,list) and initials and all(isinstance(s,str) and s for s in initials),"invalid initial_state_ids")
    need(len(initials)==len(set(initials)),"duplicate initial state ID")
    need(set(initials)<=universe,"initial state is missing from state manifest")
    need(isinstance(rows,list) and all(isinstance(r,dict) for r in rows),"rows must be objects")
    row_ids=[r.get("source_state") for r in rows]
    need(all(isinstance(s,str) and s for s in row_ids),"invalid transition source row")
    need(len(row_ids)==len(set(row_ids)),"duplicate transition row")
    need(set(row_ids)==universe,"transition rows must cover every declared kernel state")
    adjacency={}; edges=0
    for row in rows:
        src=row["source_state"]; transitions=row.get("transitions")
        need(isinstance(transitions,list) and transitions,f"{src}: transitions must be non-empty")
        targets=[]; probs=[]
        for item in transitions:
            need(isinstance(item,dict),"transition must be an object")
            dst=item.get("next_state")
            need(isinstance(dst,str) and dst,"invalid next_state")
            need(dst in universe,f"{src}: target {dst!r} missing from state manifest")
            targets.append(dst); probs.append(q(item.get("probability"),f"{src}->{dst}"))
        need(len(targets)==len(set(targets)),f"{src}: duplicate transition target")
        need(all(p>=0 for p in probs),f"{src}: negative transition probability")
        need(sum(probs,F(0))==1,f"{src}: transition row is not exactly normalized")
        adjacency[src]=[dst for dst,p in zip(targets,probs) if p>0]
        edges+=len(transitions)
    got_kernel=kernel_digest(states,initials,rows)
    need(got_kernel==expected_kernel,"transition rows do not hash to expected kernel digest")
    reachable=set(initials); todo=deque(initials)
    while todo:
        src=todo.popleft()
        for dst in adjacency[src]:
            if dst not in reachable: reachable.add(dst); todo.append(dst)
    ids=sorted(reachable); got_scope=scope_digest(ids)
    need(got_scope==expected_scope,"derived reachable-state scope does not match expected source-scope digest")
    if declared is not None:
        need(isinstance(declared,list) and all(isinstance(s,str) and s for s in declared),"declared sources must be strings")
        need(len(declared)==len(set(declared)),"duplicate declared source ID")
        subset=set(declared)
        if superset:
            need(reachable<=subset,"declared source scope omits reachable states")
            need(subset<=universe,"conservative source scope contains unknown states")
        else: need(subset==reachable,"declared source scope is not exactly the reachable state set")
    return {"status":"PASS","kernel_digest":got_kernel,"source_scope_digest":got_scope,
      "reachable_state_ids":ids,"reachable_state_count":len(ids),
      "unreachable_state_ids":sorted(universe-reachable),"transition_row_count":len(rows),
      "transition_count":edges,"scope_mode":"conservative_superset" if superset else "exact_reachable_set"}

def fixture():
    return {"version":VERSION,"state_ids":["s0","s1","s2","s3","isolated"],"initial_state_ids":["s0"],
      "rows":[
       {"source_state":"s0","transitions":[{"next_state":"s1","probability":"1/2"},{"next_state":"s2","probability":"1/2"},{"next_state":"isolated","probability":"0"}]},
       {"source_state":"s1","transitions":[{"next_state":"s1","probability":"1/4"},{"next_state":"s3","probability":"3/4"}]},
       {"source_state":"s2","transitions":[{"next_state":"s3","probability":"1"}]},
       {"source_state":"s3","transitions":[{"next_state":"s3","probability":"1"}]},
       {"source_state":"isolated","transitions":[{"next_state":"isolated","probability":"1"}]}]}

def self_test():
    good=fixture(); ids=["s0","s1","s2","s3"]; states=good["state_ids"]
    kh=kernel_digest(states,good["initial_state_ids"],good["rows"]); sh=scope_digest(ids)
    def call(obj,declared=None,superset=False,kernel=kh,scope=sh):
        raw=json.dumps(obj,sort_keys=True,separators=(",",":")).encode()
        return verify(obj,raw,hashlib.sha256(raw).hexdigest(),kernel,scope,declared,superset)
    out=call(good,ids)
    need(out["reachable_state_ids"]==ids and out["unreachable_state_ids"]==["isolated"],"incorrect BFS reachability")
    print("PASS exact-rational positive-support BFS; zero-probability edge does not make isolated reachable")
    need(call(good,states,True)["scope_mode"]=="conservative_superset","superset scope failed")
    print("PASS conservative superset mode")
    tests=[
      ("missing-reachable",lambda x:None,"not exactly the reachable",{"declared":ids[:-1]}),
      ("missing-row",lambda x:x["rows"].pop(),"cover every declared",{}),
      ("duplicate-row",lambda x:x["rows"].append(x["rows"][0]),"duplicate transition row",{}),
      ("unknown-target",lambda x:x["rows"][0]["transitions"][0].update(next_state="ghost"),"missing from state",{}),
      ("negative-probability",lambda x:x["rows"][0]["transitions"][0].update(probability="-1/2"),"negative transition",{}),
      ("bad-normalization",lambda x:x["rows"][0]["transitions"][0].update(probability="1/3"),"not exactly normalized",{}),
      ("wrong-kernel-hash",lambda x:None,"expected kernel digest",{"kernel":"wrong"}),
      ("wrong-scope-hash",lambda x:None,"expected source-scope digest",{"scope":"wrong"}),
      ("duplicate-state",lambda x:x["state_ids"].append("s0"),"duplicate state ID",{}),
      ("missing-initial",lambda x:x.update(initial_state_ids=["ghost"]),"initial state is missing",{})]
    for name,mutate,fragment,kwargs in tests:
        obj=json.loads(json.dumps(good)); mutate(obj)
        try: call(obj,**kwargs)
        except ManifestError as exc: need(fragment in str(exc),f"{name}: wrong rejection {exc}")
        else: raise AssertionError(f"accepted invalid manifest: {name}")
        print("PASS reject "+name)
    print(f"PASS {len(tests)} negative controls")

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--manifest",type=Path)
    p.add_argument("--expected-sha256"); p.add_argument("--expected-kernel-digest"); p.add_argument("--expected-source-scope-digest")
    p.add_argument("--declared-sources",type=Path); p.add_argument("--allow-conservative-superset",action="store_true")
    a=p.parse_args()
    if not a.manifest: self_test(); return
    need(all([a.expected_sha256,a.expected_kernel_digest,a.expected_source_scope_digest]),"expected digests are required")
    raw=a.manifest.read_bytes(); declared=json.loads(a.declared_sources.read_text()) if a.declared_sources else None
    print(json.dumps(verify(json.loads(raw),raw,a.expected_sha256,a.expected_kernel_digest,
      a.expected_source_scope_digest,declared,a.allow_conservative_superset),indent=2))
if __name__=="__main__": main()
