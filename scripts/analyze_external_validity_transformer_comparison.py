"""Compare frozen mBERT validity predictions with frozen character baselines."""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
MBERT=ROOT/"results/human_external_validation/mbert_external_validity_numpy_v1/replay.csv"
CHAR=ROOT/"results/human_external_validation/full_operation_300_all_sensitivity_v1/replay.csv"
OUT=ROOT/"results/human_external_validation/external_validity_model_comparison_v1"

def macro_f1(gold,pred,labels):
    vals=[]
    for label in labels:
        tp=((gold==label)&(pred==label)).sum();fp=((gold!=label)&(pred==label)).sum();fn=((gold==label)&(pred!=label)).sum()
        p=tp/(tp+fp) if tp+fp else 0;r=tp/(tp+fn) if tp+fn else 0;vals.append(2*p*r/(p+r) if p+r else 0)
    return float(np.mean(vals))

def mcnemar_exact(a_only,b_only):
    n=a_only+b_only
    if not n:return 1.0
    k=min(a_only,b_only)
    return min(1.0,2*sum(math.comb(n,i) for i in range(k+1))/(2**n))

def main():
    m=pd.read_csv(MBERT,dtype=str,keep_default_na=False)
    c=pd.read_csv(CHAR,dtype=str,keep_default_na=False)
    d=c[["command_id","participant_code","validity","v2_validity","full_validity"]].merge(m[["command_id","predicted_validity"]],on="command_id",validate="one_to_one").rename(columns={"predicted_validity":"mbert_validity"})
    labels=sorted(d.validity.unique());systems={"Candidate V2":"v2_validity","Full diversity":"full_validity","mBERT":"mbert_validity"}
    metrics={}
    for name,col in systems.items():metrics[name]={"accuracy":float((d.validity==d[col]).mean()),"macro_f1":macro_f1(d.validity,d[col],labels)}
    rng=np.random.default_rng(20261202);participants=np.array(sorted(d.participant_code.unique()));by={p:d.index[d.participant_code==p].to_numpy() for p in participants};boots={"mbert_minus_v2":[],"mbert_minus_full":[]}
    for _ in range(20000):
        sample=rng.choice(participants,size=len(participants),replace=True);idx=np.concatenate([by[p] for p in sample]);gold=d.loc[idx,"validity"].to_numpy();mb=d.loc[idx,"mbert_validity"].to_numpy();v2=d.loc[idx,"v2_validity"].to_numpy();full=d.loc[idx,"full_validity"].to_numpy();boots["mbert_minus_v2"].append((gold==mb).mean()-(gold==v2).mean());boots["mbert_minus_full"].append((gold==mb).mean()-(gold==full).mean())
    paired={}
    for name,col in [("mbert_vs_v2","v2_validity"),("mbert_vs_full","full_validity")]:
        mc=d.validity==d.mbert_validity;bc=d.validity==d[col];m_only=int((mc&~bc).sum());b_only=int((~mc&bc).sum());key="mbert_minus_v2" if col=="v2_validity" else "mbert_minus_full";arr=np.asarray(boots[key]);paired[name]={"mbert_only_correct":m_only,"baseline_only_correct":b_only,"exact_mcnemar_p":mcnemar_exact(m_only,b_only),"accuracy_difference_points":100*(metrics["mBERT"]["accuracy"]-metrics["Candidate V2" if col=="v2_validity" else "Full diversity"]["accuracy"]),"participant_cluster_bootstrap_95_ci_points":[100*float(np.quantile(arr,.025)),100*float(np.quantile(arr,.975))]}
    out={"population":"all-300 independently annotated participant-authored commands","endpoint":"raw six-class validity classification","commands":len(d),"participants":d.participant_code.nunique(),"metrics":metrics,"paired":paired,"interpretation":"mBERT has a small numerical validity-accuracy advantage, but neither paired comparison establishes superiority."}
    OUT.mkdir(parents=True,exist_ok=True);(OUT/"summary.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8");d.to_csv(OUT/"paired_replay.csv",index=False);print(json.dumps(out,indent=2))
if __name__=="__main__":main()
