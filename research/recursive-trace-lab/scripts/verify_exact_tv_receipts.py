#!/usr/bin/env python3
"""Verify exact row-wise TV receipts for finite stochastic kernels."""
from __future__ import annotations
import argparse, hashlib, json
from fractions import Fraction as F
from pathlib import Path

VERSION="rtl.exact_tv_row_receipt.v1"
SCOPE="uniform_all_reachable_source_rows"

class ReceiptError(ValueError): pass

def need(ok, message):
    if not ok: raise ReceiptError(message)

def scope_digest(ids):
    return hashlib.sha256(("rtl-source-scope-v1\n"+"\n".join(sorted(ids))+"\n").encode()).hexdigest()

def rational(value, field):
    try: return F(str(value))
    except (ValueError, TypeError, ZeroDivisionError) as exc:
        raise ReceiptError(f"{field}: invalid rational") from exc

def law_digest(state_ids, rows, key):
    row_map={row["source_state"]:{out:str(rational(value,f"{key}.{out}"))
                                  for out,value in sorted(row[key].items())} for row in rows}
    payload={"schema":"rtl.finite_joint_law.v1","source_state_ids":sorted(state_ids),
             "rows":{state:row_map[state] for state in sorted(row_map)}}
    raw=json.dumps(payload,sort_keys=True,separators=(",",":")).encode()
    return hashlib.sha256(b"rtl-finite-law-v1\n"+raw).hexdigest()

def row_tv(p,q,label):
    need(isinstance(p,dict) and isinstance(q,dict),f"{label}: laws must be objects")
    need("NEVER" in p and "NEVER" in q,f"{label}: explicit NEVER required")
    vals=[]
    for name,d in (("from",p),("to",q)):
        v={k:rational(x,f"{label}.{name}.{k}") for k,x in d.items()}
        need(all(x>=0 for x in v.values()),f"{label}.{name}: negative probability")
        need(sum(v.values(),F(0))==1,f"{label}.{name}: not exactly normalized")
        vals.append(v)
    p,q=vals
    return sum((abs(p.get(k,F(0))-q.get(k,F(0))) for k in set(p)|set(q)),F(0))/2

def verify(receipt, raw, expected_sha, pair, scope, law_from, law_to, radius):
    need(hashlib.sha256(raw).hexdigest()==expected_sha,"receipt SHA-256 mismatch")
    need(receipt.get("version")==VERSION,"unsupported receipt version")
    need(receipt.get("metric")=="total_variation","metric must be total_variation")
    need(receipt.get("scope_mode")==SCOPE,"scope must cover all reachable rows")
    need(receipt.get("pair_digest")==pair,"operator-pair digest mismatch")
    need(receipt.get("source_scope_digest")==scope,"source scope mismatch")
    need(receipt.get("from_law_digest")==law_from,"source law digest mismatch")
    need(receipt.get("to_law_digest")==law_to,"destination law digest mismatch")
    ids=receipt.get("source_state_ids")
    need(isinstance(ids,list) and ids and all(isinstance(x,str) and x for x in ids),"invalid source manifest")
    need(len(ids)==len(set(ids)),"duplicate source-state ID")
    need(scope_digest(ids)==scope,"source manifest hash mismatch")
    rows=receipt.get("rows")
    need(isinstance(rows,list) and all(isinstance(x,dict) for x in rows),"rows must be objects")
    row_ids=[x.get("source_state") for x in rows]
    need(all(isinstance(x,str) and x for x in row_ids),"every row needs a non-empty source-state ID")
    need(len(row_ids)==len(set(row_ids)),"duplicate source-state row")
    need(set(row_ids)==set(ids),"rows do not exactly cover source manifest")
    distances={x["source_state"]:row_tv(x.get("from_law"),x.get("to_law"),x["source_state"]) for x in rows}
    need(law_digest(ids,rows,"from_law")==law_from,"source law rows do not hash to declared law digest")
    need(law_digest(ids,rows,"to_law")==law_to,"destination law rows do not hash to declared law digest")
    observed=max(distances.values())
    cap=rational(radius,"declared radius")
    need(0<=cap<=1,"radius must lie in [0,1]")
    need(observed<=cap,f"observed max row TV {observed} exceeds radius {cap}")
    return {"status":"PASS","rows_verified":len(ids),"row_tv":{k:str(v) for k,v in sorted(distances.items())},
            "observed_uniform_tv":str(observed),"declared_radius":str(cap),"receipt_sha256":expected_sha}

def fixture():
    ids=["state-a","state-b","state-c"]
    rows=[
      {"source_state":"state-a","from_law":{"A@1":"1/2","B@2":"1/2","NEVER":"0"},
       "to_law":{"A@1":"9/20","B@2":"1/2","NEVER":"1/20"}},
      {"source_state":"state-b","from_law":{"C@3":"1","NEVER":"0"},
       "to_law":{"C@3":"49/50","NEVER":"1/50"}},
      {"source_state":"state-c","from_law":{"D@4":"3/4","E@5":"1/4","NEVER":"0"},
       "to_law":{"D@4":"3/4","E@5":"1/4","NEVER":"0"}}]
    return {"version":VERSION,"metric":"total_variation","scope_mode":SCOPE,"pair_digest":"pair-01",
      "source_scope_digest":scope_digest(ids),"source_state_ids":ids,
      "from_law_digest":law_digest(ids,rows,"from_law"),"to_law_digest":law_digest(ids,rows,"to_law"),"rows":rows}

def self_test():
    good=fixture()
    def call(obj,radius="1/20"):
        raw=json.dumps(obj,sort_keys=True,separators=(",",":")).encode()
        return verify(obj,raw,hashlib.sha256(raw).hexdigest(),"pair-01",good["source_scope_digest"],
                      good["from_law_digest"],good["to_law_digest"],radius)
    result=call(good); need(result["observed_uniform_tv"]=="1/20","wrong exact result")
    print("PASS exact Fraction maximum row TV = 1/20; all three source rows covered")
    tests=[
      ("missing-row",lambda x:x["rows"].pop(),"exactly cover"),
      ("duplicate-row",lambda x:x["rows"].append(x["rows"][0]),"duplicate source-state"),
      ("bad-source-id",lambda x:x["rows"][0].update(source_state=[]),"non-empty source-state"),
      ("bad-normalization",lambda x:x["rows"][0]["from_law"].update({"NEVER":"1/10"}),"not exactly normalized"),
      ("missing-NEVER",lambda x:x["rows"][0]["to_law"].pop("NEVER"),"explicit NEVER"),
      ("negative-mass",lambda x:x["rows"][0]["to_law"].update({"A@1":"-1/10","B@2":"1/2","NEVER":"3/5"}),"negative probability"),
      ("wrong-pair",lambda x:x.update(pair_digest="forged"),"operator-pair"),
      ("wrong-scope",lambda x:x.update(source_scope_digest="wrong"),"source scope"),
      ("wrong-law",lambda x:x.update(to_law_digest="wrong"),"destination law"),
      ("understated-radius",lambda x:None,"observed max row TV"),
      ("stale-law-digest",lambda x:x["rows"][0]["to_law"].update({"A@1":"2/5","B@2":"11/20","NEVER":"1/20"}),"do not hash"),
      ("unsupported-version",lambda x:x.update(version="v0"),"unsupported receipt")]
    for name,mutate,fragment in tests:
        obj=json.loads(json.dumps(good)); mutate(obj)
        try:
            if name=="understated-radius": call(obj,"0.049")
            else: call(obj)
        except ReceiptError as exc: need(fragment in str(exc),f"{name}: wrong rejection {exc}")
        else: raise AssertionError(f"accepted invalid receipt: {name}")
        print("PASS reject "+name)
    print(f"PASS {len(tests)} negative controls")

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--receipt",type=Path)
    p.add_argument("--expected-sha256"); p.add_argument("--expected-pair-digest")
    p.add_argument("--expected-source-scope-digest"); p.add_argument("--expected-from-law-digest")
    p.add_argument("--expected-to-law-digest"); p.add_argument("--maximum-radius")
    a=p.parse_args()
    if not a.receipt: self_test(); return
    vals=[a.expected_sha256,a.expected_pair_digest,a.expected_source_scope_digest,a.expected_from_law_digest,a.expected_to_law_digest,a.maximum_radius]
    need(all(vals),"all expected digests and --maximum-radius are required")
    raw=a.receipt.read_bytes()
    print(json.dumps(verify(json.loads(raw),raw,*vals),indent=2))

if __name__=="__main__": main()
