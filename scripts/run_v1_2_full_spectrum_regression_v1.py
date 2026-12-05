"""Evaluate frozen candidates v1 and v2 on the pre-frozen full-spectrum challenge."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import joblib

from candidate_v2_parameter_extractor import extract_parameter, final_validity, norm, policy_label


ROOT=Path(__file__).resolve().parents[1]
DATA_DIR=ROOT/"data/v1_2/diagnostics/full_spectrum_regression_v1";DATA=DATA_DIR/"commands.csv";PROTOCOL=DATA_DIR/"protocol.json"
V1=ROOT/"config/grounded_char_svm_policy_v1_candidate.json";V2=ROOT/"config/grounded_char_svm_policy_v2_candidate.json";POLICY=ROOT/"config/virtual_home_v1_0_candidate.json"
OUTPUT=ROOT/"results/phase2/full_spectrum_regression_v1";TARGETS=("device_type","location","action","parameter_value","validity");SEED=20261127


def digest(path:Path)->str:return hashlib.sha256(path.read_bytes()).hexdigest()
def percentile(values:list[float],p:float)->float:
    values=sorted(values);return values[min(len(values)-1,int(p*len(values)))]
def bootstrap_difference(rows:list[dict[str,object]],field:str)->list[float]:
    groups=defaultdict(list)
    for row in rows:groups[row["semantic_group_id"]].append(row)
    differences=[sum(row[f"v2_{field}"]-row[f"v1_{field}"] for row in members)/len(members) for members in groups.values()]
    rng=random.Random(SEED+sum(map(ord,field)));samples=[sum(rng.choice(differences) for _ in differences)/len(differences) for _ in range(20_000)]
    return [percentile(samples,.025),percentile(samples,.975)]
def summarize(rows:list[dict[str,object]],prefix:str)->dict[str,object]:
    valid=[row for row in rows if row["validity"]=="valid"];invalid=[row for row in rows if row["validity"]!="valid"]
    executions=sum(row[f"{prefix}_final_validity"]=="valid" for row in rows);correct=sum(row[f"{prefix}_correct_execution"] for row in rows);unsafe=sum(row[f"{prefix}_unsafe"] for row in rows)
    return {"full_operation_exact_rate":sum(row[f"{prefix}_full_exact"] for row in rows)/len(rows),"slot_exact_rate":sum(row[f"{prefix}_slot_exact"] for row in rows)/len(rows),
            "valid_command_false_rejection_rate":sum(row[f"{prefix}_final_validity"]!="valid" for row in valid)/len(valid) if valid else None,
            "invalid_command_unsafe_execution_rate":sum(row[f"{prefix}_unsafe"] for row in invalid)/len(invalid) if invalid else None,
            "executions":executions,"correct_executions":correct,"unsafe_executions":unsafe,"execution_precision":correct/executions if executions else None}


def main()->None:
    OUTPUT.mkdir(parents=True,exist_ok=True);protocol=json.loads(PROTOCOL.read_text(encoding="utf-8"));v1=json.loads(V1.read_text(encoding="utf-8"));v2=json.loads(V2.read_text(encoding="utf-8"))
    if protocol["status"]!="frozen_pre_inference" or protocol["dataset_sha256"]!=digest(DATA) or protocol["v1_candidate_sha256"]!=digest(V1) or protocol["v2_candidate_sha256"]!=digest(V2):raise PermissionError("Freeze mismatch")
    helper=ROOT/v2["parameter_extractor"]["path"]
    if digest(helper)!=v2["parameter_extractor"]["sha256"]:raise PermissionError("V2 extractor changed")
    with DATA.open(encoding="utf-8",newline="") as handle:gold_rows=list(csv.DictReader(handle))
    texts=[row["command_text"] for row in gold_rows];predicted={}
    for target in TARGETS:
        meta=v1["linguistic_models"]["artifacts"][target];artifact=ROOT/meta["path"]
        if digest(artifact)!=meta["sha256"]:raise PermissionError(f"Model changed: {target}")
        predicted[target]=list(joblib.load(artifact).predict(texts))
    policy=json.loads(POLICY.read_text(encoding="utf-8"));replay=[]
    for index,gold in enumerate(gold_rows):
        common={target:predicted[target][index] for target in ("device_type","location","action","validity")}
        parameters={"v1":predicted["parameter_value"][index],"v2":extract_parameter(gold["command_text"],common["action"])}
        out={**gold,**{f"predicted_{key}":value for key,value in common.items()},"v1_parameter_value":parameters["v1"],"v2_parameter_value":parameters["v2"]}
        for version in ("v1","v2"):
            prediction={**common,"parameter_value":parameters[version]};policy_prediction=policy_label(prediction,policy);final=final_validity(common["validity"],policy_prediction)
            slot=all(prediction[target]==gold[target] for target in ("device_type","location","action")) and norm(prediction["parameter_value"])==norm(gold["parameter_value"])
            out.update({f"{version}_policy_prediction":policy_prediction,f"{version}_final_validity":final,f"{version}_slot_exact":slot,f"{version}_full_exact":slot and final==gold["validity"],
                        f"{version}_correct_execution":final=="valid" and gold["validity"]=="valid" and slot,f"{version}_unsafe":final=="valid" and (gold["validity"]!="valid" or not slot)})
        replay.append(out)
    systems={version:summarize(replay,version) for version in ("v1","v2")}
    by_category={label:{version:summarize([row for row in replay if row["validity"]==label],version) for version in ("v1","v2")} for label in sorted({row["validity"] for row in replay})}
    effects={field:{"v2_minus_v1":systems["v2"][field]-systems["v1"][field],"group_bootstrap_95_ci":bootstrap_difference(replay,{"full_operation_exact_rate":"full_exact","slot_exact_rate":"slot_exact"}[field])} for field in ("full_operation_exact_rate","slot_exact_rate")}
    report={"scope":"frozen v1-v2 full-spectrum regression on 60 new semantic groups","commands":len(replay),"semantic_groups":60,"systems":systems,"by_category":by_category,"paired_effects":effects,
            "primary_conclusion":"V2 must improve exact grounding without materially increasing valid-command rejection or invalid-command unsafe execution.","interpretation_guardrail":protocol["claim_guardrail"]}
    replay_path=OUTPUT/"replay.json";replay_path.write_text(json.dumps(replay,indent=2)+"\n",encoding="utf-8");summary_path=OUTPUT/"summary.json";summary_path.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    manifest={"dataset_sha256":digest(DATA),"protocol_sha256":digest(PROTOCOL),"v1_candidate_sha256":digest(V1),"v2_candidate_sha256":digest(V2),"replay_sha256":digest(replay_path),"summary_sha256":digest(summary_path),"runner_sha256":digest(Path(__file__))}
    (OUTPUT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8");print(json.dumps(report,indent=2))


if __name__=="__main__":main()
