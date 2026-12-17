#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Score cross-language retrieval outputs against grader-side source annotations."""
from __future__ import annotations
import argparse, json, math, random, re, statistics, sys
from collections import defaultdict
from pathlib import Path

CASE_SCHEMA = "symthaea.polyglot.retrieval-case.v0"
RESULT_SCHEMA = "symthaea.polyglot.retrieval-result.v0"
SPLITS = {"development", "calibration", "qualification"}
CONSTRUCTIONS = {"native_origin", "query_language_swap", "evidence_language_swap", "code_switched_query", "scope_mutation"}
DIMENSIONS = {"none", "query_language", "evidence_language"}
ORIGINS = {"native", "parallel_native", "professional_translation", "machine_translation", "mirror_or_reprint"}
HEX64 = re.compile(r"^[0-9a-f]{64}$")
LANG = re.compile(r"^[a-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$")
CASE_KEYS = {"schema_version","case_id","semantic_family_id","split","construction","contrast_group_id","contrast_dimension","query_language","query_languages","query_mode","query_semantics_id","evidence_bundle_id","evidence_equivalence_id","equivalence_status","domain","gold_sources","adjudication"}
SOURCE_KEYS = {"source_id","source_root_sha256","language","relevance_grade","answer_critical","origin_kind"}
RESULT_KEYS = {"schema_version","run_id","system_id","system_revision","corpus_revision","index_revision","budget_profile_sha256","budget_max_results","budget_max_evidence_tokens","budget_max_retrieval_calls","budget_max_latency_ms","case_id","retrieved","retrieval_latency_ms","evidence_tokens","retrieval_calls"}
ITEM_KEYS = {"source_id","source_root_sha256","language","rank","score"}

class ContractError(ValueError): pass

def need_str(v, name):
    if not isinstance(v,str) or not v.strip(): raise ContractError(f"{name} must be a non-empty string")
    return v

def digest(v,name):
    if not isinstance(v,str) or not HEX64.fullmatch(v): raise ContractError(f"{name} must be lowercase SHA-256")
    return v

def language(v,name):
    if not isinstance(v,str) or not LANG.fullmatch(v): raise ContractError(f"{name} must be a BCP-47-like tag")
    return v

def string_list(v,name):
    if not isinstance(v,list) or not v or any(not isinstance(x,str) or not x.strip() for x in v) or v != sorted(set(v)):
        raise ContractError(f"{name} must be sorted unique non-empty strings")
    return v

def load_jsonl(path):
    rows=[]
    with Path(path).open(encoding="utf-8") as f:
        for n,line in enumerate(f,1):
            if not line.strip(): continue
            try: row=json.loads(line)
            except json.JSONDecodeError as e: raise ContractError(f"{path}:{n}: invalid JSON: {e}") from e
            if not isinstance(row,dict): raise ContractError(f"{path}:{n}: row must be object")
            rows.append(row)
    return rows

def canonical_sources(sources):
    return tuple(sorted((s["source_id"],s["source_root_sha256"],s["language"],s["relevance_grade"],s["answer_critical"],s["origin_kind"]) for s in sources))

def validate_cases(cases):
    if not cases: raise ContractError("empty case manifest")
    ids=set(); family_split={}; root_splits=defaultdict(set); groups=defaultdict(list)
    for i,c in enumerate(cases):
        w=f"case[{i}]"
        if not isinstance(c,dict) or set(c)!=CASE_KEYS: raise ContractError(f"{w}: exact key set required")
        if c["schema_version"]!=CASE_SCHEMA: raise ContractError(f"{w}: schema mismatch")
        cid=need_str(c["case_id"],f"{w}.case_id")
        if cid in ids: raise ContractError(f"duplicate case_id {cid}")
        ids.add(cid)
        family=need_str(c["semantic_family_id"],f"{w}.semantic_family_id")
        split=c["split"]
        if split not in SPLITS: raise ContractError(f"{w}: invalid split")
        if family in family_split and family_split[family]!=split: raise ContractError("semantic family crosses splits")
        family_split[family]=split
        if c["construction"] not in CONSTRUCTIONS or c["contrast_dimension"] not in DIMENSIONS: raise ContractError(f"{w}: invalid construction/dimension")
        group=c["contrast_group_id"]
        if group is not None: need_str(group,f"{w}.contrast_group_id")
        q=language(c["query_language"],f"{w}.query_language")
        qlangs=string_list(c["query_languages"],f"{w}.query_languages")
        for lang in qlangs: language(lang,f"{w}.query_languages")
        if c["query_mode"]=="monolingual" and (len(qlangs)!=1 or qlangs[0]!=q): raise ContractError(f"{w}: monolingual language mismatch")
        if c["query_mode"]=="code_switched" and len(qlangs)<2: raise ContractError(f"{w}: code-switch requires >=2 languages")
        if c["query_mode"] not in {"monolingual","code_switched"}: raise ContractError(f"{w}: invalid query_mode")
        need_str(c["query_semantics_id"],f"{w}.query_semantics_id")
        for k in ("evidence_bundle_id","evidence_equivalence_id"):
            if c[k] is not None: need_str(c[k],f"{w}.{k}")
        if c["equivalence_status"] not in {"not_applicable","human_adjudicated","machine_translated_unreviewed"}: raise ContractError(f"{w}: invalid equivalence status")
        need_str(c["domain"],f"{w}.domain")
        sources=c["gold_sources"]
        if not isinstance(sources,list) or not sources: raise ContractError(f"{w}: gold_sources empty")
        source_ids=set(); critical=0
        for j,s in enumerate(sources):
            sw=f"{w}.gold_sources[{j}]"
            if not isinstance(s,dict) or set(s)!=SOURCE_KEYS: raise ContractError(f"{sw}: source schema mismatch")
            sid=need_str(s["source_id"],f"{sw}.source_id")
            if sid in source_ids: raise ContractError(f"{w}: duplicate gold source id")
            source_ids.add(sid); root=digest(s["source_root_sha256"],f"{sw}.root"); root_splits[root].add(split)
            language(s["language"],f"{sw}.language")
            if type(s["relevance_grade"]) is not int or not 0<=s["relevance_grade"]<=3: raise ContractError(f"{sw}: relevance grade must be 0..3")
            if type(s["answer_critical"]) is not bool: raise ContractError(f"{sw}: answer_critical must be bool")
            if s["origin_kind"] not in ORIGINS: raise ContractError(f"{sw}: invalid origin_kind")
            if s["answer_critical"]:
                critical+=1
                if s["relevance_grade"]==0: raise ContractError(f"{sw}: answer-critical must have positive relevance")
        if not critical: raise ContractError(f"{w}: no answer-critical source")
        a=c["adjudication"]
        if not isinstance(a,dict) or set(a)!={"status","reviewer_count","protocol_sha256"}: raise ContractError(f"{w}: adjudication fields invalid")
        if a["status"]!="human_adjudicated" or type(a["reviewer_count"]) is not int or a["reviewer_count"]<2: raise ContractError(f"{w}: requires two human adjudicators")
        digest(a["protocol_sha256"],f"{w}.adjudication.protocol")
        dim=c["contrast_dimension"]
        if dim=="none":
            if group is not None or c["construction"] not in {"native_origin","code_switched_query","scope_mutation"}: raise ContractError(f"{w}: non-contrast construction invalid")
        else:
            if not group: raise ContractError(f"{w}: contrast group required")
            if c["construction"] != ("query_language_swap" if dim=="query_language" else "evidence_language_swap"): raise ContractError(f"{w}: construction/dimension mismatch")
            groups[group].append(c)
    for root,splits in root_splits.items():
        if len(splits)>1: raise ContractError("source root crosses data splits")
    for gid,g in groups.items():
        if len(g)<2 or len({x["semantic_family_id"] for x in g})!=1 or len({x["split"] for x in g})!=1 or len({x["contrast_dimension"] for x in g})!=1: raise ContractError(f"contrast {gid}: family/split/dimension mismatch")
        if g[0]["contrast_dimension"]=="query_language":
            if len({x["query_semantics_id"] for x in g})!=1 or len({x["evidence_bundle_id"] for x in g})!=1 or g[0]["evidence_bundle_id"] is None or len({canonical_sources(x["gold_sources"]) for x in g})!=1 or len({x["query_language"] for x in g})<2: raise ContractError(f"query contrast {gid}: query language must be the only intervention")
        else:
            if len({x["query_semantics_id"] for x in g})!=1 or len({x["query_language"] for x in g})!=1 or len({x["evidence_equivalence_id"] for x in g})!=1 or g[0]["evidence_equivalence_id"] is None or any(x["equivalence_status"]!="human_adjudicated" for x in g): raise ContractError(f"evidence contrast {gid}: equivalence/query contract failed")
            if len({tuple(sorted({s["language"] for s in x["gold_sources"] if s["answer_critical"]})) for x in g})<2: raise ContractError(f"evidence contrast {gid}: evidence language did not vary")

def validate_results(results,cases):
    case_ids={c["case_id"] for c in cases}; seen=set(); systems={}; source_ids={}
    for i,r in enumerate(results):
        w=f"result[{i}]"
        if not isinstance(r,dict) or set(r)!=RESULT_KEYS or r["schema_version"]!=RESULT_SCHEMA: raise ContractError(f"{w}: result schema invalid")
        for f in ("run_id","system_id","system_revision","corpus_revision","index_revision"): need_str(r[f],f"{w}.{f}")
        if r["case_id"] not in case_ids: raise ContractError(f"{w}: unknown case")
        budget=digest(r["budget_profile_sha256"],f"{w}.budget profile")
        bfields=("budget_max_results","budget_max_evidence_tokens","budget_max_retrieval_calls","budget_max_latency_ms")
        for f in bfields:
            if type(r[f]) is not int or r[f]<1: raise ContractError(f"{w}.{f}: positive integer required")
        contract=(r["run_id"],r["system_revision"],r["corpus_revision"],r["index_revision"],budget,*(r[f] for f in bfields))
        if r["system_id"] in systems and systems[r["system_id"]]!=contract: raise ContractError("system mixes run/model/corpus/index/budget revisions")
        systems[r["system_id"]]=contract
        key=(r["system_id"],r["case_id"])
        if key in seen: raise ContractError("duplicate system/case result")
        seen.add(key)
        latency=r["retrieval_latency_ms"]
        if type(latency) not in (int,float) or not math.isfinite(latency) or latency<0 or latency>r["budget_max_latency_ms"]: raise ContractError("retrieval latency invalid or over budget")
        for f in ("evidence_tokens","retrieval_calls"):
            if type(r[f]) is not int or r[f]<0: raise ContractError(f"{w}.{f}: non-negative integer required")
        if r["evidence_tokens"]>r["budget_max_evidence_tokens"] or r["retrieval_calls"]>r["budget_max_retrieval_calls"]: raise ContractError("retrieval exceeded budget")
        items=r["retrieved"]
        if not isinstance(items,list) or len(items)>r["budget_max_results"]: raise ContractError("retrieved list invalid or exceeds result cap")
        ranks=[]; seen_ids=set()
        for j,x in enumerate(items):
            if not isinstance(x,dict) or set(x)!=ITEM_KEYS: raise ContractError("retrieved item schema invalid")
            sid=need_str(x["source_id"],"retrieved source_id"); root=digest(x["source_root_sha256"],"retrieved source_root"); lang=language(x["language"],"retrieved language")
            if sid in seen_ids: raise ContractError("duplicate retrieved source id")
            seen_ids.add(sid)
            if type(x["rank"]) is not int or x["rank"]<1: raise ContractError("rank must be positive integer")
            ranks.append(x["rank"])
            if x["score"] is not None and (type(x["score"]) not in (int,float) or not math.isfinite(x["score"])): raise ContractError("score must be finite or null")
            if sid in source_ids and source_ids[sid]!=(root,lang): raise ContractError("canonical source id changes root/language across systems")
            source_ids[sid]=(root,lang)
        if ranks!=list(range(1,len(ranks)+1)): raise ContractError("ranks must be contiguous and ordered")
    if not systems: raise ContractError("no systems")
    if len({x[2] for x in systems.values()})!=1 or len({x[4:] for x in systems.values()})!=1: raise ContractError("systems must share corpus revision and budget profile")
    expected={(sid,cid) for sid in systems for cid in case_ids}
    if seen!=expected: raise ContractError(f"incomplete matrix: missing {len(expected-seen)}, extra {len(seen-expected)}")
    return systems

def dcg(grades): return sum((2**g-1)/math.log2(i+2) for i,g in enumerate(grades))

def case_metrics(case,result,k,evidence_language=None):
    gold=[s for s in case["gold_sources"] if evidence_language is None or s["language"]==evidence_language]
    critical={s["source_id"] for s in gold if s["answer_critical"]}; critical_roots={s["source_root_sha256"] for s in gold if s["answer_critical"]}
    relevant={s["source_id"] for s in gold if s["relevance_grade"]>0}; byid={s["source_id"]:s for s in gold}
    if not critical: raise ContractError("evidence language slice has no critical gold source")
    ranked=result["retrieved"][:k]; ids=[x["source_id"] for x in ranked]; roots=[x["source_root_sha256"] for x in ranked]
    languages=[x["language"] for x in ranked]; hits=set(ids); hit_roots=set(roots)
    critical_hit=hits&critical; relevant_hit=hits&relevant
    non_query={s["source_id"] for s in gold if s["answer_critical"] and s["language"] not in set(case["query_languages"])}
    relevant_languages={s["language"] for s in gold if s["relevance_grade"]>0}; critical_languages={s["language"] for s in gold if s["answer_critical"]}
    hit_rel_languages={byid[sid]["language"] for sid in hits if sid in byid and byid[sid]["relevance_grade"]>0}
    hit_crit_languages={byid[sid]["language"] for sid in hits if sid in byid and byid[sid]["answer_critical"]}
    grades=[byid.get(sid,{}).get("relevance_grade",0) for sid in ids]
    ideal=sorted((s["relevance_grade"] for s in gold),reverse=True)[:k]; denom=dcg(ideal)
    first=next((i+1 for i,sid in enumerate(ids) if sid in critical),None)
    unique=len(set(roots))/len(roots) if roots else None
    return {"critical_source_recall":len(critical_hit)/len(critical),"critical_root_recall":len(hit_roots&critical_roots)/len(critical_roots),"relevant_source_recall":len(relevant_hit)/len(relevant) if relevant else 0.0,"non_query_language_critical_recall":len(hits&non_query)/len(non_query) if non_query else None,"critical_evidence_language_coverage":len(hit_crit_languages)/len(critical_languages) if critical_languages else None,"relevant_evidence_language_coverage":len(hit_rel_languages)/len(relevant_languages) if relevant_languages else None,"query_language_alignment":sum(lang in case["query_languages"] for lang in languages)/len(languages) if languages else None,"ndcg":dcg(grades)/denom if denom else 0.0,"mrr_critical":1/first if first else 0.0,"unique_root_fraction":unique,"duplicate_root_rate":1-unique if unique is not None else None}

_case_metrics = case_metrics

def clusters(cases):
    parent={c["case_id"]:c["case_id"] for c in cases}
    def find(x):
        while parent[x]!=x: parent[x]=parent[parent[x]]; x=parent[x]
        return x
    owner={}
    for c in cases:
        keys=[("family",c["semantic_family_id"])]+[("root",s["source_root_sha256"]) for s in c["gold_sources"]]
        for key in keys:
            prior=owner.setdefault(key,c["case_id"]); a,b=find(c["case_id"]),find(prior)
            if a!=b: parent[b]=a
    out=defaultdict(list)
    for c in cases: out[find(c["case_id"])].append(c["case_id"])
    return list(out.values())

def aggregate(xs):
    v=[x for x in xs if x is not None]
    return statistics.mean(v) if v else None

def bootstrap(vals,groups,reps,seed,minimum):
    if len(groups)<minimum or reps<=0: return None
    rng=random.Random(seed); out=[]
    for _ in range(reps):
        draw=[rng.choice(groups) for _ in groups]; flat=[vals[cid] for g in draw for cid in g]
        if flat: out.append(statistics.mean(flat))
    out.sort()
    return [out[int(.025*(len(out)-1))],out[int(.975*(len(out)-1))]] if out else None

def system_report(cases,result_map,ks,reps,seed,minimum):
    metrics={k:{c["case_id"]:case_metrics(c,result_map[c["case_id"]],k) for c in cases} for k in ks}; group=clusters(cases)
    qlang={}; critical_lang=sorted({s["language"] for c in cases for s in c["gold_sources"] if s["answer_critical"]})
    for lang in sorted({c["query_language"] for c in cases}):
        subset=[c for c in cases if c["query_language"]==lang]
        qlang[lang]={f"critical_root_recall@{k}":aggregate([metrics[k][c["case_id"]]["critical_root_recall"] for c in subset]) for k in ks}|{"case_count":len(subset)}
    elang={}; qxe={}
    for lang in critical_lang:
        subset=[c for c in cases if any(s["answer_critical"] and s["language"]==lang for s in c["gold_sources"])]
        elang[lang]={}
        langm={k:{c["case_id"]:case_metrics(c,result_map[c["case_id"]],k,lang) for c in subset} for k in ks}
        for k in ks:
            for metric in ("critical_source_recall","critical_root_recall","relevant_source_recall","ndcg","mrr_critical"):
                elang[lang][f"{metric}@{k}"]=aggregate([langm[k][c["case_id"]][metric] for c in subset])
        elang[lang]["case_count"]=len(subset)
    for q in sorted({c["query_language"] for c in cases}):
        qxe[q]={}
        for e in critical_lang:
            subset=[c for c in cases if c["query_language"]==q and any(s["answer_critical"] and s["language"]==e for s in c["gold_sources"])]
            if subset:
                qxe[q][e]={}
                for k in ks:
                    qxe[q][e][f"critical_root_recall@{k}"]=aggregate([case_metrics(c,result_map[c["case_id"]],k,e)["critical_root_recall"] for c in subset])
                qxe[q][e]["case_count"]=len(subset)
    overall={}
    for k in ks:
        for metric in ("critical_source_recall","critical_root_recall","relevant_source_recall","non_query_language_critical_recall","critical_evidence_language_coverage","relevant_evidence_language_coverage","query_language_alignment","ndcg","mrr_critical","unique_root_fraction","duplicate_root_rate"):
            overall[f"{metric}@{k}"]=aggregate([metrics[k][c["case_id"]][metric] for c in cases])
        overall[f"critical_root_recall@{k}_family_source_cluster_bootstrap_95ci"]=bootstrap({c["case_id"]:metrics[k][c["case_id"]]["critical_root_recall"] for c in cases},group,reps,seed+k,minimum)
        qv=[qlang[l][f"critical_root_recall@{k}"] for l in qlang]
        ev=[elang[l][f"critical_root_recall@{k}"] for l in elang]
        overall[f"query_language_macro_critical_root_recall@{k}"]=aggregate(qv)
        overall[f"worst_query_language_critical_root_recall@{k}"]=min(qv) if qv else None
        overall[f"evidence_language_macro_critical_root_recall@{k}"]=aggregate(ev)
        overall[f"worst_critical_evidence_language_root_recall@{k}"]=min(ev) if ev else None
    contrasts=defaultdict(list)
    for c in cases:
        if c["contrast_group_id"]: contrasts[c["contrast_group_id"]].append(c)
    contrast_reports=[]
    for gid,g in sorted(contrasts.items()):
        row={"contrast_group_id":gid,"dimension":g[0]["contrast_dimension"],"variants":[]}
        for c in g:
            v={"case_id":c["case_id"],"query_language":c["query_language"],"critical_evidence_languages":sorted({s["language"] for s in c["gold_sources"] if s["answer_critical"]})}
            for k in ks:
                v[f"critical_root_recall@{k}"]=metrics[k][c["case_id"]]["critical_root_recall"]
                v[f"ndcg@{k}"]=metrics[k][c["case_id"]]["ndcg"]
            row["variants"].append(v)
        for k in ks:
            rr=[metrics[k][c["case_id"]]["critical_root_recall"] for c in g]; nn=[metrics[k][c["case_id"]]["ndcg"] for c in g]
            row[f"absolute_critical_root_recall_range@{k}"]=max(rr)-min(rr); row[f"absolute_ndcg_range@{k}"]=max(nn)-min(nn)
        contrast_reports.append(row)
    rows=list(result_map.values())
    return {"system_id":rows[0]["system_id"],"system_revision":rows[0]["system_revision"],"corpus_revision":rows[0]["corpus_revision"],"index_revision":rows[0]["index_revision"],"budget_profile_sha256":rows[0]["budget_profile_sha256"],"case_count":len(cases),"independent_question_source_clusters":len(group),"inference_eligible":len(group)>=minimum,"overall":overall,"per_query_language":qlang,"per_critical_evidence_language":elang,"per_query_evidence_language":qxe,"language_swap_contrasts":contrast_reports,"mean_retrieval_latency_ms":statistics.mean(r["retrieval_latency_ms"] for r in rows),"p95_retrieval_latency_ms":sorted(r["retrieval_latency_ms"] for r in rows)[math.ceil(.95*len(rows))-1],"mean_evidence_tokens":statistics.mean(r["evidence_tokens"] for r in rows),"mean_retrieval_calls":statistics.mean(r["retrieval_calls"] for r in rows)}

def evaluate(cases,results,split,ks=(1,5,10),bootstrap_reps=1000,seed=20261217,min_independent_clusters=30):
    if split not in SPLITS: raise ContractError("invalid split")
    if not ks or any(type(k) is not int or k<1 for k in ks): raise ContractError("k must be positive integers")
    if type(bootstrap_reps) is not int or bootstrap_reps<0 or type(min_independent_clusters) is not int or min_independent_clusters<2: raise ContractError("invalid bootstrap configuration")
    validate_cases(cases); selected=[c for c in cases if c["split"]==split]
    if not selected: raise ContractError("no cases in selected split")
    selected_ids={c["case_id"] for c in selected}
    if any(r.get("case_id") not in selected_ids for r in results): raise ContractError("result file contains rows outside selected split")
    validate_results(results,selected); systems=sorted({r["system_id"] for r in results}); by={}
    reports=[]
    for i,sid in enumerate(systems):
        by[sid]={r["case_id"]:r for r in results if r["system_id"]==sid}
        reports.append(system_report(selected,by[sid],ks,bootstrap_reps,seed+i*1009,min_independent_clusters))
    comparisons=[]; group=clusters(selected)
    for i,base in enumerate(systems):
        for cand in systems[i+1:]:
            for k in ks:
                deltas={c["case_id"]:case_metrics(c,by[cand][c["case_id"]],k)["critical_root_recall"]-case_metrics(c,by[base][c["case_id"]],k)["critical_root_recall"] for c in selected}
                point=statistics.mean(deltas.values()); ci=None
                if len(group)>=min_independent_clusters and bootstrap_reps:
                    rng=random.Random(seed+len(comparisons)+17); sample=[]
                    for _ in range(bootstrap_reps):
                        draw=[rng.choice(group) for _ in group]; vals=[deltas[cid] for g in draw for cid in g]
                        if vals: sample.append(statistics.mean(vals))
                    sample.sort(); ci=[sample[int(.025*(len(sample)-1))],sample[int(.975*(len(sample)-1))]] if sample else None
                comparisons.append({"baseline_system_id":base,"candidate_system_id":cand,"metric":f"critical_root_recall@{k}","candidate_minus_baseline":point,"paired_cluster_bootstrap_95ci":ci,"independent_clusters":len(group),"inference_eligible":len(group)>=min_independent_clusters})
    return {"schema_version":"symthaea.polyglot.retrieval-report.v0","split":split,"case_count":len(selected),"semantic_family_count":len({c["semantic_family_id"] for c in selected}),"source_root_count":len({s["source_root_sha256"] for c in selected for s in c["gold_sources"]}),"systems":reports,"paired_system_comparisons":comparisons,"interpretation_boundary":"Retrieval metrics only; no claim of source truth, authenticity, semantic equivalence, final entailment or generated-answer correctness."}

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--cases",type=Path,required=True); p.add_argument("--results",type=Path,required=True); p.add_argument("--split",choices=sorted(SPLITS),required=True); p.add_argument("--k",type=int,nargs="+",default=[1,5,10]); p.add_argument("--bootstrap-reps",type=int,default=1000); p.add_argument("--min-independent-clusters",type=int,default=30); p.add_argument("--seed",type=int,default=20261217); p.add_argument("--out",type=Path); a=p.parse_args(argv)
    try:
        r=evaluate(load_jsonl(a.cases),load_jsonl(a.results),a.split,a.k,a.bootstrap_reps,a.seed,a.min_independent_clusters); text=json.dumps(r,indent=2,sort_keys=True)+"\n"
        a.out.write_text(text,encoding="utf-8") if a.out else sys.stdout.write(text)
        return 0
    except (ContractError,OSError,json.JSONDecodeError) as e:
        print(f"error: {e}",file=sys.stderr); return 2
if __name__=="__main__": raise SystemExit(main())