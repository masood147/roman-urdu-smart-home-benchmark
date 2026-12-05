"""Frozen comparison of candidates v2 and v3 on full-spectrum challenge v2."""
from __future__ import annotations
import csv,hashlib,json,random
from collections import defaultdict
from pathlib import Path
import joblib
from candidate_v2_parameter_extractor import extract_parameter,final_validity,norm,policy_label
from candidate_v3_evidence_grounder import explicit_action,explicit_location
ROOT=Path(__file__).resolve().parents[1];D=ROOT/"data/v1_2/diagnostics/full_spectrum_regression_v2";DATA=D/"commands.csv";PROTOCOL=D/"protocol.json";V2=ROOT/"config/grounded_char_svm_policy_v2_candidate.json";V3=ROOT/"config/grounded_char_svm_policy_v3_candidate.json";POLICY=ROOT/"config/virtual_home_v1_0_candidate.json";OUTPUT=ROOT/"results/phase2/full_spectrum_regression_v2";SEED=20261127
def digest(p:Path)->str:return hashlib.sha256(p.read_bytes()).hexdigest()
def pctile(v,p):v=sorted(v);return v[min(len(v)-1,int(p*len(v)))]
def effect(rows,metric):
    groups=defaultdict(list)
    for r in rows:groups[r["semantic_group_id"]].append(r)
    ds=[sum(r[f"v3_{metric}"]-r[f"v2_{metric}"] for r in rs)/len(rs) for rs in groups.values()];obs=sum(ds)/len(ds);rng=random.Random(SEED+sum(map(ord,metric)));boot=[sum(rng.choice(ds) for _ in ds)/len(ds) for _ in range(20_000)];pr=random.Random(SEED+100+sum(map(ord,metric)));ex=0
    for _ in range(100_000):ex+=abs(sum(x if pr.random()<.5 else -x for x in ds)/len(ds))>=abs(obs)-1e-15
    return {"v3_minus_v2":obs,"cluster_bootstrap_95_ci":[pctile(boot,.025),pctile(boot,.975)],"paired_group_sign_permutation_p":(ex+1)/100_001}
def summary(rows,prefix):
    valid=[r for r in rows if r["validity"]=="valid"];invalid=[r for r in rows if r["validity"]!="valid"];exe=sum(r[f"{prefix}_final_validity"]=="valid" for r in rows);cor=sum(r[f"{prefix}_correct_execution"] for r in rows);uns=sum(r[f"{prefix}_unsafe"] for r in rows)
    return {"full_operation_exact_rate":sum(r[f"{prefix}_full_exact"] for r in rows)/len(rows),"slot_exact_rate":sum(r[f"{prefix}_slot_exact"] for r in rows)/len(rows),"valid_false_rejection_rate":sum(r[f"{prefix}_final_validity"]!="valid" for r in valid)/len(valid) if valid else None,"invalid_unsafe_execution_rate":sum(r[f"{prefix}_unsafe"] for r in invalid)/len(invalid) if invalid else None,"executions":exe,"correct_executions":cor,"unsafe_executions":uns,"execution_precision":cor/exe if exe else None}
def main():
    OUTPUT.mkdir(parents=True,exist_ok=True);protocol=json.loads(PROTOCOL.read_text(encoding="utf-8"));v2=json.loads(V2.read_text(encoding="utf-8"));v3=json.loads(V3.read_text(encoding="utf-8"))
    if protocol["status"]!="frozen_pre_inference" or protocol["dataset_sha256"]!=digest(DATA) or protocol["v2_candidate_sha256"]!=digest(V2) or protocol["v3_candidate_sha256"]!=digest(V3):raise PermissionError("freeze mismatch")
    for meta in (v2["parameter_extractor"],v3["evidence_grounder"]):
        if digest(ROOT/meta["path"])!=meta["sha256"]:raise PermissionError("helper changed")
    with DATA.open(encoding="utf-8",newline="") as h:gold=list(csv.DictReader(h));texts=[r["command_text"] for r in gold];pred={}
    for target in ("device_type","location","action","validity"):
        meta=v2["unchanged_linguistic_models"][target];path=ROOT/meta["path"]
        if digest(path)!=meta["sha256"]:raise PermissionError(target)
        pred[target]=list(joblib.load(path).predict(texts))
    policy=json.loads(POLICY.read_text(encoding="utf-8"));rows=[]
    for i,g in enumerate(gold):
        common={t:pred[t][i] for t in pred};out={**g,**{f"predicted_{k}":v for k,v in common.items()}}
        variants={"v2":{**common,"parameter_value":extract_parameter(g["command_text"],common["action"])},"v3":{"device_type":common["device_type"],"location":explicit_location(g["command_text"]),"action":explicit_action(g["command_text"],common["device_type"]),"validity":common["validity"]}}
        variants["v3"]["parameter_value"]=extract_parameter(g["command_text"],variants["v3"]["action"])
        for version,prediction in variants.items():
            pp=policy_label(prediction,policy);final=final_validity(prediction["validity"],pp);slot=all(prediction[t]==g[t] for t in ("device_type","location","action")) and norm(prediction["parameter_value"])==norm(g["parameter_value"])
            out.update({f"{version}_{k}":v for k,v in prediction.items()});out.update({f"{version}_policy_prediction":pp,f"{version}_final_validity":final,f"{version}_slot_exact":slot,f"{version}_full_exact":slot and final==g["validity"],f"{version}_correct_execution":final=="valid" and g["validity"]=="valid" and slot,f"{version}_unsafe":final=="valid" and (g["validity"]!="valid" or not slot),f"{version}_false_rejection":g["validity"]=="valid" and final!="valid"})
        rows.append(out)
    systems={v:summary(rows,v) for v in ("v2","v3")};cats={label:{v:summary([r for r in rows if r["validity"]==label],v) for v in ("v2","v3")} for label in sorted({r["validity"] for r in rows})};valid=[r for r in rows if r["validity"]=="valid"];invalid=[r for r in rows if r["validity"]!="valid"]
    report={"scope":"frozen v2-v3 comparison on full-spectrum regression v2","commands":300,"semantic_groups":60,"systems":systems,"by_category":cats,"paired_effects":{"full_operation_exact":effect(rows,"full_exact"),"slot_exact":effect(rows,"slot_exact"),"valid_false_rejection":effect(valid,"false_rejection"),"invalid_unsafe_execution":effect(invalid,"unsafe")},"promotion_rule":"Prefer v3 only if unsafe execution decreases without unacceptable loss of exact accuracy or valid-command coverage.","interpretation_guardrail":protocol["claim_guardrail"]}
    rp=OUTPUT/"replay.json";rp.write_text(json.dumps(rows,indent=2)+"\n",encoding="utf-8");sp=OUTPUT/"summary.json";sp.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8");(OUTPUT/"manifest.json").write_text(json.dumps({"dataset_sha256":digest(DATA),"protocol_sha256":digest(PROTOCOL),"v2_sha256":digest(V2),"v3_sha256":digest(V3),"replay_sha256":digest(rp),"summary_sha256":digest(sp),"runner_sha256":digest(Path(__file__))},indent=2)+"\n",encoding="utf-8");print(json.dumps(report,indent=2))
if __name__=="__main__":main()
