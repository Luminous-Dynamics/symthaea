#!/usr/bin/env python3
"""Verify one bundle linking kernel reachability, exact TV and finite-sample TV receipts."""
from __future__ import annotations
import argparse, hashlib, importlib.util, json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,HERE/path)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod
reach=load("rtl_reach","verify_reachable_source_manifest.py")
exact=load("rtl_exact","verify_exact_tv_receipts.py")
weiss=load("rtl_weiss","verify_weissman_tv_receipt.py")

class BundleError(ValueError): pass
def need(ok,msg):
    if not ok: raise BundleError(msg)
def canon(obj): return json.dumps(obj,sort_keys=True,separators=(",",":")).encode()

def make_operator_pair_contract(derived,provenance,scope,edge_id,true_law,approx_law):
    target_digest=hashlib.sha256(
      b"rtl-target-set-v1\n"+canon(sorted(provenance["target_state_ids"]))).hexdigest()
    return {
      "schema":"rtl.operator_pair_contract.v1",
      "edge_id":edge_id,
      "true_model_digest":derived["kernel_digest"],
      "true_law_digest":true_law,
      "approximation_law_digest":approx_law,
      "controller_id":provenance["controller_id"],
      "controller_digest":provenance["controller_digest"],
      "controller_semantics":provenance["controller_semantics"],
      "state_schema":provenance["state_schema"],
      "target_set_digest":target_digest,
      "source_scope_digest":scope,
      "clock_id":provenance["clock_id"],
      "clock_unit":provenance["clock_unit"],
      "clock_origin":provenance["clock_origin"],
      "environment_id":provenance["environment_id"],
      "environment_digest":provenance["environment_digest"],
      "data_epoch":provenance["data_epoch"],
      "calibration_data_digest":provenance["calibration_data_digest"],
      "law_schema":"first_hit_destination_elapsed_raw_ticks_never_v1",
      "duration_semantics":"exact_elapsed_raw_ticks",
      "censor_semantics":"uncensored_eventual_or_explicit_never",
      "nonarrival_token":"NEVER",
    }

def pair_digest(contract):
    return hashlib.sha256(b"rtl-operator-pair-v1\n"+canon(contract)).hexdigest()

def verify_bundle(bundle,expected_bundle_sha256,raw_bundle):
    need(hashlib.sha256(raw_bundle).hexdigest()==expected_bundle_sha256,"bundle SHA-256 mismatch")
    k=bundle.get("kernel"); need(isinstance(k,dict) and isinstance(k.get("manifest"),dict),"missing kernel manifest")
    km=k["manifest"]; kr=canon(km)
    derived=reach.verify(km,kr,k["expected_sha256"],k["expected_kernel_digest"],
      k["expected_source_scope_digest"],k.get("declared_source_ids"),k.get("allow_conservative_superset",False))
    scope=derived["source_scope_digest"]
    provenance=k.get("provenance")
    need(isinstance(provenance,dict),"missing controller/kernel provenance")
    for field in ("model_digest","controller_id","controller_digest","controller_semantics",
                  "state_schema","clock_id","clock_unit","clock_origin","environment_id","environment_digest",
                  "data_epoch","calibration_data_digest","target_state_ids","target_set_digest"):
        need(field in provenance,f"missing kernel provenance field: {field}")
    need(provenance["model_digest"]==derived["kernel_digest"],
         "provenance model digest does not match derived kernel")
    for field in ("controller_id","controller_semantics","state_schema","clock_id","clock_unit","clock_origin",
                  "environment_id","data_epoch"):
        need(isinstance(provenance[field],str) and provenance[field].strip(),
             f"empty kernel provenance field: {field}")
    for field in ("controller_digest","environment_digest","calibration_data_digest"):
        digest=provenance[field]
        need(isinstance(digest,str) and len(digest)==64
             and all(c in "0123456789abcdef" for c in digest),
             f"invalid {field} provenance digest")
    targets=provenance["target_state_ids"]
    need(isinstance(targets,list) and targets and all(isinstance(x,str) and x in km["state_ids"] for x in targets),
         "kernel target set contains unknown or missing state IDs")
    need(len(targets)==len(set(targets)),"duplicate target state ID in kernel provenance")
    expected_target_digest=hashlib.sha256(
      b"rtl-target-set-v1\\n"+canon(sorted(targets))).hexdigest()
    need(provenance["target_set_digest"]==expected_target_digest,
         "kernel target-set digest mismatch")

    exact_block=bundle.get("exact_tv")
    need(isinstance(exact_block,dict) and isinstance(exact_block.get("receipt"),dict),
         "an exact-TV receipt block is required to bind the operator pair")
    true_law=exact_block.get("expected_from_law_digest")
    approx_law=exact_block.get("expected_to_law_digest")
    need(isinstance(true_law,str) and true_law and isinstance(approx_law,str) and approx_law,
         "exact-TV receipt must identify true and approximate law digests")
    edge_id=bundle.get("edge_id")
    need(isinstance(edge_id,str) and edge_id.strip(),"missing operator edge ID")
    pair_contract=make_operator_pair_contract(
      derived,provenance,scope,edge_id,true_law,approx_law)
    computed_pair=pair_digest(pair_contract)
    need(bundle.get("operator_pair_contract")==pair_contract,
         "operator-pair contract differs from identities derived from kernel and receipts")
    need(bundle.get("operator_pair_digest")==computed_pair,
         "operator-pair digest does not match the derived operator contract")

    pair=computed_pair
    checks={"kernel_reachability":derived,"kernel_provenance":provenance,
            "operator_pair_contract":pair_contract,"operator_pair_digest":pair}
    e=exact_block
    rec=e["receipt"]
    need(rec.get("pair_digest")==pair,"exact-TV receipt pair differs from computed operator pair")
    checks["exact_tv"]=exact.verify(rec,canon(rec),e["expected_sha256"],pair,scope,
      e["expected_from_law_digest"],e["expected_to_law_digest"],e["maximum_radius"])
    w=bundle.get("weissman")
    if w is not None:
        rec=w.get("receipt"); need(isinstance(rec,dict),"missing Weissman receipt")
        need(rec.get("pair_digest")==pair,"Weissman receipt pair differs from computed operator pair")
        checks["weissman"]=weiss.verify(rec,canon(rec),w["expected_sha256"],pair,scope,
          w["family_id"],w["candidate_set_digest"],w["selected_pair_digest"],
          w["family_alpha"],w["family_size"],w["declared_radius"])
    return {"status":"PASS","bundle_sha256":expected_bundle_sha256,
      "operator_pair_digest":pair,"operator_pair_contract":pair_contract,
      "source_scope_digest":scope,"reachable_state_ids":derived["reachable_state_ids"],
      "receipt_checks":checks}

def fixture():
    km=reach.fixture(); ids=["s0","s1","s2","s3"]; scope=reach.source_scope_digest(ids)
    raw=canon(km)
    kernel={"manifest":km,"expected_sha256":hashlib.sha256(raw).hexdigest(),
      "expected_kernel_digest":reach.kernel_digest(km["state_ids"],km["initial_state_ids"],km["rows"]),
      "expected_source_scope_digest":scope,"declared_source_ids":ids}
    targets=["s3"]
    kernel["provenance"]={"model_digest":kernel["expected_kernel_digest"],
      "controller_id":"fixture-controller","controller_digest":"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
      "controller_semantics":"state_conditioned_memoryless_policy","state_schema":"FixtureState.v1",
      "clock_id":"fixture-clock-v1","clock_unit":"tick","clock_origin":"episode_start_monotonic",
      "environment_id":"fixture-world-layout-01",
      "environment_digest":"eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
      "data_epoch":"fixture-calibration-epoch-01",
      "calibration_data_digest":"ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
      "target_state_ids":targets,
      "target_set_digest":hashlib.sha256(b"rtl-target-set-v1\n"+canon(targets)).hexdigest()}
    rows=[{"source_state":s,"from_law":{"GOAL@2":"4/5","FAIL@3":"1/10","NEVER":"1/10"},
      "to_law":{"GOAL@2":"3/4","FAIL@3":"1/10","NEVER":"3/20"}} for s in ids]
    p=exact.law_digest(ids,rows,"from_law"); q=exact.law_digest(ids,rows,"to_law")
    edge_id="fixture-handoff-01"
    derived={"kernel_digest":kernel["expected_kernel_digest"]}
    pair_contract=make_operator_pair_contract(derived,kernel["provenance"],scope,edge_id,p,q)
    pair=pair_digest(pair_contract)
    er={"version":exact.VERSION,"metric":"total_variation","scope_mode":exact.SCOPE,"pair_digest":pair,
      "source_scope_digest":scope,"source_state_ids":ids,"from_law_digest":p,"to_law_digest":q,"rows":rows}
    eraw=canon(er); exact_block={"receipt":er,"expected_sha256":hashlib.sha256(eraw).hexdigest(),
      "expected_from_law_digest":p,"expected_to_law_digest":q,"maximum_radius":"1/20"}
    outcomes=["GOAL@2","FAIL@3","NEVER"]
    sr={"version":weiss.VERSION,"metric":"total_variation","scope_mode":weiss.SCOPE,
      "sampling_assumption":weiss.SAMPLING,"pair_digest":pair,"selected_pair_digest":pair,
      "candidate_set_digest":"candidates-1","family_id":"family-1","family_alpha":"0.05","family_size":16,
      "source_scope_digest":scope,"source_state_ids":ids,"outcome_ids":outcomes,
      "rows":[{"source_state":s,"counts":{"GOAL@2":320,"FAIL@3":40,"NEVER":40}} for s in ids]}
    srraw=canon(sr); rho=weiss.radius(400,3,16,.05)
    wb={"receipt":sr,"expected_sha256":hashlib.sha256(srraw).hexdigest(),"family_id":"family-1",
      "candidate_set_digest":"candidates-1","selected_pair_digest":pair,"family_alpha":"0.05",
      "family_size":16,"declared_radius":str(rho+1e-8)}
    return {"edge_id":edge_id,"operator_pair_contract":pair_contract,"operator_pair_digest":pair,"kernel":kernel,"exact_tv":exact_block,"weissman":wb}

def self_test():
    good=fixture(); raw=canon(good); sha=hashlib.sha256(raw).hexdigest()
    out=verify_bundle(good,sha,raw)
    need(out["status"]=="PASS" and "exact_tv" in out["receipt_checks"] and "weissman" in out["receipt_checks"],
      "integrated positive fixture failed")
    print("PASS integrated reachability + exact Fraction TV + Weissman receipt bundle")
    permuted=dict(reversed(list(out["operator_pair_contract"].items())))
    need(pair_digest(permuted)==out["operator_pair_digest"],
         "operator-pair digest changed under canonical key-order permutation")
    print("PASS canonical operator-pair digest is invariant to dictionary key order")
    cases=[
      ("bundle-hash",lambda x:None,"bundle SHA-256"),
      ("omitted-reachable",lambda x:(x["kernel"].update(declared_source_ids=["s0"]),x["kernel"].update(allow_conservative_superset=True)),"omits reachable"),
      ("exact-scope",lambda x:x["exact_tv"]["receipt"].update(source_scope_digest="wrong"),"source-state manifest"),
      ("exact-pair",lambda x:x["exact_tv"]["receipt"].update(pair_digest="wrong"),"pair differs"),
      ("stat-pair",lambda x:x["weissman"]["receipt"].update(pair_digest="wrong"),"pair differs"),
      ("stat-sampling",lambda x:x["weissman"]["receipt"].update(sampling_assumption="dependent"),"conditionally i.i.d."),
      ("stat-selection",lambda x:x["weissman"]["receipt"].update(candidate_set_digest="wrong"),"candidate set digest"),
      ("kernel-model-digest",lambda x:x["kernel"]["provenance"].update(model_digest="wrong"),"does not match derived kernel"),
      ("kernel-controller-digest",lambda x:x["kernel"]["provenance"].update(controller_digest="bad"),"invalid controller"),
      ("kernel-target-set",lambda x:x["kernel"]["provenance"].update(target_state_ids=["ghost"]),"unknown or missing"),
      ("kernel-target-digest",lambda x:x["kernel"]["provenance"].update(target_set_digest="bad"),"target-set digest"),
      ("no-provenance",lambda x:x["kernel"].pop("provenance"),"missing controller/kernel provenance"),
      ("operator-pair-digest",lambda x:x.update(operator_pair_digest="stale"),"operator-pair digest"),
      ("operator-pair-clock",lambda x:x["operator_pair_contract"].update(clock_id="wrong-clock"),"contract differs"),
      ("environment-context-changed",lambda x:x["kernel"]["provenance"].update(environment_digest="9999999999999999999999999999999999999999999999999999999999999999"),"contract differs"),
      ("calibration-epoch-changed",lambda x:x["kernel"]["provenance"].update(data_epoch="new-calibration-epoch"),"contract differs"),
      ("stale-law-endpoint",lambda x:x["exact_tv"].update(expected_from_law_digest="forged-law"),"contract differs"),
      ("wrong-edge-identity",lambda x:x.update(edge_id="other-edge"),"contract differs"),
      ("no-tv-receipt",lambda x:(x.pop("exact_tv"),x.pop("weissman")),"exact-TV receipt block is required")]
    for name,mutate,fragment in cases:
        obj=json.loads(json.dumps(good)); mutate(obj)
        for key in ("exact_tv","weissman"):
            if key in obj: obj[key]["expected_sha256"]=hashlib.sha256(canon(obj[key]["receipt"])).hexdigest()
        raw2=canon(obj); supplied="0"*64 if name=="bundle-hash" else hashlib.sha256(raw2).hexdigest()
        try: verify_bundle(obj,supplied,raw2)
        except (BundleError,reach.ManifestError,exact.ReceiptError,weiss.ReceiptError,KeyError) as exc:
            need(fragment in str(exc),f"{name}: wrong rejection {exc}")
        else: raise AssertionError(f"accepted invalid bundle: {name}")
        print("PASS reject "+name)
    print(f"PASS {len(cases)} integrated negative controls")

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--bundle",type=Path); p.add_argument("--expected-bundle-sha256")
    a=p.parse_args()
    if not a.bundle: self_test(); return
    need(a.expected_bundle_sha256,"--expected-bundle-sha256 is required")
    raw=a.bundle.read_bytes()
    print(json.dumps(verify_bundle(json.loads(raw),a.expected_bundle_sha256,raw),indent=2))
if __name__=="__main__": main()
