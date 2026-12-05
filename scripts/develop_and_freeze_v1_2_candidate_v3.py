"""Develop v3 on full-spectrum-v1 replay, then freeze before a new challenge."""

from __future__ import annotations

import hashlib,json
from pathlib import Path

from candidate_v2_parameter_extractor import extract_parameter,final_validity,norm,policy_label
from candidate_v3_evidence_grounder import explicit_action,explicit_location


ROOT=Path(__file__).resolve().parents[1];V2=ROOT/"config/grounded_char_svm_policy_v2_candidate.json";POLICY=ROOT/"config/virtual_home_v1_0_candidate.json";DEV=ROOT/"results/phase2/full_spectrum_regression_v1/replay.json";OUTPUT=ROOT/"results/phase2/grounded_char_svm_policy_v3_development";CONFIG=ROOT/"config/grounded_char_svm_policy_v3_candidate.json"
def digest(path:Path)->str:return hashlib.sha256(path.read_bytes()).hexdigest()
def main()->None:
    OUTPUT.mkdir(parents=True,exist_ok=True);v2=json.loads(V2.read_text(encoding="utf-8"));policy=json.loads(POLICY.read_text(encoding="utf-8"));rows=json.loads(DEV.read_text(encoding="utf-8"));evaluated=[]
    for row in rows:
        prediction={"device_type":row["predicted_device_type"],"location":explicit_location(row["command_text"]),"action":explicit_action(row["command_text"],row["predicted_device_type"]),"validity":row["predicted_validity"]}
        prediction["parameter_value"]=extract_parameter(row["command_text"],prediction["action"]);policy_prediction=policy_label(prediction,policy);final=final_validity(prediction["validity"],policy_prediction)
        slot=all(prediction[target]==row[target] for target in ("device_type","location","action")) and norm(prediction["parameter_value"])==norm(row["parameter_value"])
        evaluated.append({**row,**{f"v3_{key}":value for key,value in prediction.items()},"v3_policy_prediction":policy_prediction,"v3_final_validity":final,"v3_slot_exact":slot,"v3_full_exact":slot and final==row["validity"],"v3_correct_execution":final=="valid" and row["validity"]=="valid" and slot,"v3_unsafe":final=="valid" and (row["validity"]!="valid" or not slot)})
    valid=[r for r in evaluated if r["validity"]=="valid"];invalid=[r for r in evaluated if r["validity"]!="valid"]
    summary={"scope":"candidate-v3 development on full-spectrum regression v1","commands":len(evaluated),"full_operation_exact_rate":sum(r["v3_full_exact"] for r in evaluated)/len(evaluated),"slot_exact_rate":sum(r["v3_slot_exact"] for r in evaluated)/len(evaluated),"valid_false_rejection_rate":sum(r["v3_final_validity"]!="valid" for r in valid)/len(valid),"invalid_unsafe_execution_rate":sum(r["v3_unsafe"] for r in invalid)/len(invalid),"unsafe_executions":sum(r["v3_unsafe"] for r in evaluated),"guardrail":"Full-spectrum v1 motivated v3; development evidence only."}
    replay_path=OUTPUT/"replay.json";replay_path.write_text(json.dumps(evaluated,indent=2)+"\n",encoding="utf-8");summary_path=OUTPUT/"summary.json";summary_path.write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    helper=ROOT/"scripts/candidate_v3_evidence_grounder.py";config={"candidate_id":"grounded-char-svm-policy-v3","status":"frozen_after_full_spectrum_v1_development_before_full_spectrum_v2_inference","frozen_date":"2026-11-27","parent_candidate":v2["candidate_id"],"parent_candidate_sha256":digest(V2),"unchanged_linguistic_models":v2["unchanged_linguistic_models"],"parameter_extractor":v2["parameter_extractor"],"evidence_grounder":{"path":"scripts/candidate_v3_evidence_grounder.py","sha256":digest(helper),"location_rule":"explicit alias required","action_rule":"explicit cue required after removing device phrase","missing_evidence":"empty slot leading to ambiguous rejection"},"decision_policy":v2["decision_policy"],"output_schema":v2["output_schema"],"evaluation_metric":v2["evaluation_metric"],"development_evidence":{"replay_sha256":digest(DEV),"summary_sha256":digest(summary_path)},"guardrails":["Full-spectrum v1 is development evidence only.","V3 remains unchanged during full-spectrum v2 inference.","Synthetic Roman Urdu scope only."]}
    CONFIG.write_text(json.dumps(config,indent=2)+"\n",encoding="utf-8");manifest={"config_sha256":digest(CONFIG),"development_replay_sha256":digest(DEV),"summary_sha256":digest(summary_path),"replay_sha256":digest(replay_path),"grounder_sha256":digest(helper),"runner_sha256":digest(Path(__file__))};(OUTPUT/"freeze_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8");print(json.dumps({**summary,"candidate_config_sha256":digest(CONFIG)},indent=2))
if __name__=="__main__":main()
