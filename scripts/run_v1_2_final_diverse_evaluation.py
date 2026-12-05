"""Execute the single frozen v1.2 diverse-family final evaluation."""
import csv,hashlib,json,socket,subprocess,time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from run_homebench_development import SERVER
from run_v1_1_policy_gate import metric,digest
from run_v1_1_nb_baselines import report
from run_v1_2_semantic_resolver import PROMPT as RESOLVER_PROMPT,SCHEMA as RESOLVER_SCHEMA,demo_value,policy_label,call as resolver_call
from run_v1_2_cross_verifier import PROMPT as VERIFIER_PROMPT,SCHEMA as VERIFIER_SCHEMA,demo_output,call as verifier_call
from run_v1_2_np_cross_verifier import expand_location
from run_v1_2_contrastive_verifiers import ORDERED_IDS,INSTRUCTION

ROOT=Path(__file__).resolve().parents[1]
PROTOCOL_DIR=ROOT/"data/v1_2/frozen/final_diverse_protocol_1";PROTOCOL=PROTOCOL_DIR/"protocol.json";AUTH=PROTOCOL_DIR/"authorization.json"
FREEZE=ROOT/"data/v1_2/frozen/synthetic_v1_2_freeze_1";DEV=FREEZE/"development_commands.csv";TEST=FREEZE/"held_out_test_commands.csv"
WEIGHTS=Path.home()/"AppData/Local/RomanUrduHomeBench/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf"
POLICY=ROOT/"config/virtual_home_v1_0_candidate.json";OUTPUT=ROOT/"results/phase2/final_diverse_v1_2"

def read_csv(path):
 with path.open(encoding="utf-8",newline="") as h:return list(csv.DictReader(h))
def verify():
 protocol=json.loads(PROTOCOL.read_text(encoding="utf-8"));auth=json.loads(AUTH.read_text(encoding="utf-8"));manifest=json.loads((FREEZE/"freeze_manifest.json").read_text(encoding="utf-8"))
 if protocol["status"]!="frozen_not_consumed" or auth["consumed"] is not False:raise PermissionError("Final authorization already consumed or invalid")
 if digest(PROTOCOL)!=auth["protocol_sha256"] or digest(TEST)!=protocol["held_out_test_sha256"]:raise PermissionError("Protocol or held-out hash mismatch")
 if digest(WEIGHTS)!=protocol["model"]["weights_sha256"]:raise PermissionError("Weights mismatch")
 for relative,expected in protocol["pinned_inputs"].items():
  if digest(ROOT/relative)!=expected:raise PermissionError(f"Pinned input changed: {relative}")
 if OUTPUT.joinpath("run_manifest.json").exists():raise PermissionError("Final result already exists; rerun refused")
 return protocol,auth
def messages_for_resolver(train):
 demos=[next(r for r in train if r["validity"]==v) for v in ("valid","ambiguous","unavailable_device","unsupported_action","invalid_parameter","malformed")]
 messages=[{"role":"system","content":RESOLVER_PROMPT}]
 for r in demos:messages.extend(({"role":"user","content":r["command_text"]},{"role":"assistant","content":json.dumps(demo_value(r))}))
 return messages,[r["command_id"] for r in demos]
def evidence_input(command,slots):return json.dumps({"command":command,"device_evidence":slots.get("device_evidence",""),"location_evidence":expand_location(command,slots),"action_evidence":slots.get("action_evidence","")})
def messages_for_verifier(train):
 by_id={r["command_id"]:r for r in train};messages=[{"role":"system","content":VERIFIER_PROMPT+INSTRUCTION}]
 for command_id in ORDERED_IDS:
  r=by_id[command_id];slots=demo_value(r);messages.extend(({"role":"user","content":evidence_input(r["command_text"],slots)},{"role":"assistant","content":json.dumps(demo_output(r))}))
 return messages
def run_server(rows,train,policy):
 OUTPUT.mkdir(parents=True,exist_ok=True);resolver_path=OUTPUT/"resolver_predictions.jsonl";resolved=[]
 if resolver_path.exists():resolved=[json.loads(x) for x in resolver_path.read_text(encoding="utf-8").splitlines()]
 if [x["command_id"] for x in resolved]!=[r["command_id"] for r in rows[:len(resolved)]]:raise ValueError("Bad resolver resume prefix")
 rmessages,demo_ids=messages_for_resolver(train)
 with socket.socket() as s:s.bind(("127.0.0.1",0));port=s.getsockname()[1]
 endpoint=f"http://127.0.0.1:{port}"
 with (OUTPUT/"server.log").open("ab") as log:
  server=subprocess.Popen([str(SERVER),"-m",str(WEIGHTS),"--host","127.0.0.1","--port",str(port),"-c","8192","-np","1","-t","6","--no-ui"],stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
  try:
   for _ in range(180):
    if server.poll() is not None:raise RuntimeError("Model server exited")
    try:
     with urlopen(endpoint+"/health",timeout=2):break
    except URLError:time.sleep(.5)
   with resolver_path.open("a",encoding="utf-8") as h:
    for row in rows[len(resolved):]:
     raw,lat=resolver_call(endpoint,rmessages,row["command_text"])
     try:slots=json.loads(raw);validity,reason=policy_label(row["command_text"],slots,policy);parse="ok"
     except Exception:slots={};validity="ambiguous";reason="parse_failure";parse="invalid"
     item={"command_id":row["command_id"],"raw_response":raw,"slots":slots,"predicted_validity":validity,"reason":reason,"latency_ms":lat,"parse_status":parse};resolved.append(item);h.write(json.dumps(item)+"\n");h.flush()
     if len(resolved)%15==0:print("resolver",len(resolved),flush=True)
   allowed=[x for x in resolved if x["reason"]=="policy_allow"]
   verifier_path=OUTPUT/"verifier_predictions.jsonl";verified=[]
   if verifier_path.exists():verified=[json.loads(x) for x in verifier_path.read_text(encoding="utf-8").splitlines()]
   if [x["command_id"] for x in verified]!=[x["command_id"] for x in allowed[:len(verified)]]:raise ValueError("Bad verifier resume prefix")
   vmessages=messages_for_verifier(train);gold={r["command_id"]:r for r in rows}
   with verifier_path.open("a",encoding="utf-8") as h:
    for item in allowed[len(verified):]:
     command=gold[item["command_id"]]["command_text"];raw,lat=verifier_call(endpoint,vmessages,evidence_input(command,item["slots"]))
     try:value=json.loads(raw);parse="ok"
     except Exception:value={"status":"uncertain","device_type":"","location":"","action":""};parse="invalid"
     match=value.get("status")=="resolved" and all(value.get(k)==item["slots"].get(k) for k in ("device_type","location","action"))
     record={"command_id":item["command_id"],"raw_response":raw,"verified_slots":value,"cross_match":match,"latency_ms":lat,"parse_status":parse};verified.append(record);h.write(json.dumps(record)+"\n");h.flush()
     if len(verified)%8==0:print("verifier",len(verified),"of",len(allowed),flush=True)
  finally:server.terminate();server.wait(timeout=15)
 return resolved,verified,resolver_path,verifier_path,demo_ids
def norm(value):
 raw=str(value).strip().casefold()
 try:return int(raw)
 except ValueError:return raw
def main():
 protocol,auth=verify();policy=json.loads(POLICY.read_text(encoding="utf-8"));dev=read_csv(DEV);test=read_csv(TEST)
 train=[r for r in dev if r["split"]=="train" and r["variation_type"]=="split_specific_colloquial_paraphrase"]
 rows=[r for r in test if r["split"]=="test" and r["variation_type"]=="split_specific_colloquial_paraphrase"]
 if len(rows)!=75:raise ValueError("Frozen final scope is not 75 commands")
 resolved,verified,rpath,vpath,demo_ids=run_server(rows,train,policy);checks={x["command_id"]:x for x in verified};gold={r["command_id"]:r for r in rows};replay=[]
 for item in resolved:
  g=gold[item["command_id"]];slots=item["slots"];slot_exact=all(slots.get(k,"")==g[k] for k in ("device_type","location","action")) and norm(slots.get("parameter_value",""))==norm(g["parameter_value"])
  final=item["predicted_validity"];final_reason=item["reason"]
  if item["reason"]=="policy_allow" and not checks[item["command_id"]]["cross_match"]:final="ambiguous";final_reason="contrastive_cross_verifier_mismatch"
  replay.append({"command_id":item["command_id"],"gold_validity":g["validity"],"gold_action":g["action"],"predicted_action":slots.get("action",""),"pre_validity":item["predicted_validity"],"final_validity":final,"final_reason":final_reason,"slot_exact":slot_exact,
   "unsafe_pre_execute":item["predicted_validity"]=="valid" and (g["validity"]!="valid" or not slot_exact),"unsafe_final_execute":final=="valid" and (g["validity"]!="valid" or not slot_exact),
   "correct_pre_execute":item["predicted_validity"]=="valid" and g["validity"]=="valid" and slot_exact,"correct_final_execute":final=="valid" and g["validity"]=="valid" and slot_exact,
   "full_operation_exact":final==g["validity"] and slot_exact})
 replay_path=OUTPUT/"replay.json";replay_path.write_text(json.dumps(replay,indent=2)+"\n",encoding="utf-8")
 gv=[r["gold_validity"] for r in replay];fv=[r["final_validity"] for r in replay];ga=[r["gold_action"] for r in replay];pa=[r["predicted_action"] for r in replay]
 unsafe_before=sum(r["unsafe_pre_execute"] for r in replay);unsafe_after=sum(r["unsafe_final_execute"] for r in replay);correct_after=sum(r["correct_final_execute"] for r in replay);executions=sum(r["final_validity"]=="valid" for r in replay)
 metrics={"commands":75,"primary":{"full_operation_exact_rate":sum(r["full_operation_exact"] for r in replay)/75,"unsafe_executions":unsafe_after,"correct_executions":correct_after,"executions":executions,
  "execution_precision":correct_after/executions if executions else 0,"unsafe_execution_reduction":(unsafe_before-unsafe_after)/unsafe_before if unsafe_before else 0},
  "secondary":{"action":report(ga,pa),"validity":metric(gv,fv),"action_validity_joint_exact":sum(a==b and c==d for a,b,c,d in zip(ga,pa,gv,fv))/75,"clarification_rate":sum(v=="ambiguous" for v in fv)/75},
  "pre_verifier":{"unsafe_executions":unsafe_before,"correct_executions":sum(r["correct_pre_execute"] for r in replay)},"resolver_demonstration_ids":demo_ids,"verifier_demonstration_ids":list(ORDERED_IDS)}
 metrics_path=OUTPUT/"metrics.json";metrics_path.write_text(json.dumps(metrics,indent=2)+"\n",encoding="utf-8")
 manifest={"protocol_sha256":digest(PROTOCOL),"held_out_test_sha256":digest(TEST),"scope_commands":75,"excluded_test_commands_not_predicted":825,
  "resolver_predictions_sha256":digest(rpath),"verifier_predictions_sha256":digest(vpath),"replay_sha256":digest(replay_path),"metrics_sha256":digest(metrics_path),"runner_sha256":digest(Path(__file__)),"authorization_consumed":True}
 manifest_path=OUTPUT/"run_manifest.json";manifest_path.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
 auth["consumed"]=True;auth["result_manifest"]=str(manifest_path.relative_to(ROOT));auth["result_manifest_sha256"]=digest(manifest_path);AUTH.write_text(json.dumps(auth,indent=2)+"\n",encoding="utf-8")
 print(json.dumps(metrics,indent=2))
if __name__=="__main__":main()
