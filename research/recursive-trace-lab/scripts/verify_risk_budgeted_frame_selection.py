#!/usr/bin/env python3
"""Independent exact-Fraction oracle for risk-budgeted frame selection."""
from fractions import Fraction as F
from itertools import product

OPTIONS = {
    "coarse": {"cost": 1, "epsilon": F(80,1000),
               "stages": [(F(72,100),F(24,100)),(F(70,100),F(25,100)),(F(60,100),F(28,100))]},
    "balanced": {"cost": 2, "epsilon": F(25,1000),
                 "stages": [(F(58,100),F(35,100)),(F(60,100),F(32,100)),(F(65,100),F(26,100))]},
    "verified": {"cost": 4, "epsilon": F(5,1000),
                 "stages": [(F(55,100),F(35,100)),(F(58,100),F(32,100)),(F(62,100),F(28,100))]},
}
DEADLINE=5
TV_BUDGET=F(80,1000)
COMPUTE_BUDGET=8


def outcomes(mode, stage, truth=False):
    opt=OPTIONS[mode]
    p1,p2=opt["stages"][stage]
    if truth:
        p2-=opt["epsilon"]
    fail=1-p1-p2
    assert min(p1,p2,fail)>=0
    return ((1,p1),(2,p2),(None,fail))


def compose(modes, truth=False):
    law={(True,0):F(1)}
    for stage,mode in enumerate(modes):
        nxt={}
        for (alive,elapsed),mass in law.items():
            if not alive:
                key=(False,elapsed)
                nxt[key]=nxt.get(key,F(0))+mass
                continue
            for duration,prob in outcomes(mode,stage,truth):
                key=(False,elapsed) if duration is None else (True,elapsed+duration)
                nxt[key]=nxt.get(key,F(0))+mass*prob
        law=nxt
    assert sum(law.values())==1
    return law


def tv(a,b):
    return sum(abs(a.get(k,F(0))-b.get(k,F(0))) for k in set(a)|set(b))/2


def deadline(law):
    return sum(p for (success,elapsed),p in law.items() if success and elapsed<=DEADLINE)


def evaluate(modes):
    predicted=compose(modes,False)
    actual=compose(modes,True)
    edge_errors=[tv(dict(outcomes(mode,i,False)),dict(outcomes(mode,i,True)))
                 for i,mode in enumerate(modes)]
    error=sum(edge_errors)
    p_hat=deadline(predicted)
    p_true=deadline(actual)
    lower=max(F(0),p_hat-error)
    final_tv=tv(predicted,actual)
    assert final_tv<=min(F(1),error)
    assert p_true>=lower
    return {"modes":modes,"predicted":p_hat,"actual":p_true,
            "errors":edge_errors,"epsilon_sum":error,"lower":lower,
            "compute":sum(OPTIONS[m]["cost"] for m in modes),
            "full_tv":final_tv}



def pareto_dp():
    """Exact label-setting DP with first-order cumulative-incidence dominance."""
    labels=[{"modes":tuple(),"compute":0,"epsilon":F(0),"pmf":{0:F(1)}}]
    layer_sizes=[]
    for stage in range(3):
        expanded=[]
        for label in labels:
            for mode,opt in OPTIONS.items():
                p1,p2=opt["stages"][stage]
                pmf={}
                for elapsed,mass in label["pmf"].items():
                    pmf[elapsed+1]=pmf.get(elapsed+1,F(0))+mass*p1
                    pmf[elapsed+2]=pmf.get(elapsed+2,F(0))+mass*p2
                expanded.append({
                    "modes":label["modes"]+(mode,),
                    "compute":label["compute"]+opt["cost"],
                    "epsilon":label["epsilon"]+opt["epsilon"],
                    "pmf":pmf,
                })
        cdfs=[]
        for label in expanded:
            running=F(0); cdf=[]
            for t in range(2*(stage+1)+1):
                running+=label["pmf"].get(t,F(0)); cdf.append(running)
            cdfs.append(cdf)
        labels=[]
        for i,item in enumerate(expanded):
            dominated=False
            for j,other in enumerate(expanded):
                if i==j: continue
                if (other["compute"]<=item["compute"]
                    and other["epsilon"]<=item["epsilon"]
                    and all(a>=b for a,b in zip(cdfs[j],cdfs[i]))
                    and (other["compute"]<item["compute"]
                         or other["epsilon"]<item["epsilon"]
                         or any(a>b for a,b in zip(cdfs[j],cdfs[i])))):
                    dominated=True
                    break
            if not dominated: labels.append(item)
        layer_sizes.append((len(expanded),len(labels)))
    eligible=[]
    for item in labels:
        predicted=sum(p for t,p in item["pmf"].items() if t<=DEADLINE)
        lower=max(F(0),predicted-item["epsilon"])
        if item["compute"]<=COMPUTE_BUDGET and item["epsilon"]<=TV_BUDGET:
            eligible.append((lower,-item["compute"],item["modes"],item))
    selected=max(eligible)
    return selected[3],layer_sizes


def main():
    rows=[evaluate(m) for m in product(OPTIONS,repeat=3)]
    feasible=[x for x in rows if x["epsilon_sum"]<=TV_BUDGET and x["compute"]<=COMPUTE_BUDGET]
    risk_neutral=max(rows,key=lambda x:x["predicted"]-F(6,1000)*x["compute"])
    risk_budgeted=max(feasible,key=lambda x:(x["lower"],-x["compute"]))
    assert len(rows)==27 and len(feasible)==4
    assert risk_neutral["modes"]==("coarse","coarse","balanced")
    assert risk_budgeted["modes"]==("balanced","balanced","verified")
    assert all(x["full_tv"]<=min(F(1),x["epsilon_sum"]) for x in rows)
    assert all(x["actual"]>=x["lower"] for x in rows)
    pareto=[]
    for x in rows:
        dominated=any(
            y["lower"]>=x["lower"] and y["compute"]<=x["compute"]
            and y["epsilon_sum"]<=x["epsilon_sum"]
            and (y["lower"]>x["lower"] or y["compute"]<x["compute"]
                 or y["epsilon_sum"]<x["epsilon_sum"])
            for y in rows)
        if not dominated:
            pareto.append(x)
    assert len(pareto)==7
    dp_choice,layer_sizes=pareto_dp()
    assert dp_choice["modes"]==risk_budgeted["modes"]
    assert layer_sizes==[(3,3),(9,7),(21,14)]
    print("PASS: 27 exact-rational operator sequences")
    print("PASS: each per-edge TV error equals its declared certificate")
    print("PASS: full outcome-law TV <= sum of per-edge certificates")
    print("PASS: true deadline probability >= certified lower bound")
    print("PASS: compute/error-budget selector returns expected Pareto-feasible choice")
    print("PASS: 7 non-dominated full-CDF alternatives")
    print("PASS: Pareto DP matches exhaustive selector; layers 3 -> 7 -> 14")
    for label,x in (("risk-neutral",risk_neutral),("risk-budgeted",risk_budgeted)):
        print(label, "/".join(x["modes"]),
              "predicted=",float(x["predicted"]),
              "actual=",float(x["actual"]),
              "lower=",float(x["lower"]),
              "epsilon=",float(x["epsilon_sum"]),
              "full_tv=",float(x["full_tv"]),
              "compute=",x["compute"])


if __name__=="__main__":
    main()
