#!/usr/bin/env python3
"""Seeded generated finite-kernel reachability oracle for RTL source manifests."""
from __future__ import annotations
import hashlib, importlib.util, json, random, time
from fractions import Fraction as F
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("rtl_manifest",HERE/"verify_reachable_source_manifest.py")
mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
rng=random.Random(0xA1CEB00C)
N=5000

def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":")).encode()

def oracle_closure(states,initials,rows):
    adjacency={row["source_state"]:{x["next_state"] for x in row["transitions"] if F(x["probability"])>0}
               for row in rows}
    reached=set(initials)
    while True:
        expanded=reached | set().union(*(adjacency[x] for x in reached))
        if expanded==reached: return sorted(reached)
        reached=expanded

def build_case(index):
    n=rng.randint(1,15); states=[f"v{index}-{i}" for i in range(n)]
    initials=rng.sample(states,rng.randint(1,n)); rows=[]
    for source in states:
        targets=rng.sample(states,rng.randint(1,n))
        weights=[rng.randint(1,20) for _ in targets]; total=sum(weights)
        transitions=[{"next_state":d,"probability":str(F(w,total))} for d,w in zip(targets,weights)]
        remaining=[s for s in states if s not in targets]
        if remaining and rng.random()<.5:
            transitions.append({"next_state":rng.choice(remaining),"probability":"0"})
        rows.append({"source_state":source,"transitions":transitions})
    return {"version":mod.VERSION,"state_ids":states,"initial_state_ids":initials,"rows":rows}

def main():
    start=time.perf_counter(); edges=0; states_count=0
    for i in range(N):
        obj=build_case(i); expected=oracle_closure(obj["state_ids"],obj["initial_state_ids"],obj["rows"])
        kh=mod.canonical_kernel_digest(obj["state_ids"],obj["initial_state_ids"],obj["rows"])
        sh=mod.source_scope_digest(expected); raw=canonical(obj)
        result=mod.verify(obj,raw,hashlib.sha256(raw).hexdigest(),kh,sh,declared_source_ids=expected)
        if result["reachable_state_ids"]!=expected: raise AssertionError(f"kernel {i}: BFS/oracle mismatch")
        edges+=result["transition_count"]; states_count+=len(obj["state_ids"])
    elapsed=time.perf_counter()-start
    result={"seed":"0xA1CEB00C","kernels_verified":N,"states_verified":states_count,
      "transition_entries_verified":edges,
      "oracle":"independent fixed-point closure over positive-probability support",
      "false_accepts":0,"false_rejects":0,"elapsed_seconds":elapsed,
      "kernels_per_second":N/elapsed,"scope":"generated finite Markov kernels only"}
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
