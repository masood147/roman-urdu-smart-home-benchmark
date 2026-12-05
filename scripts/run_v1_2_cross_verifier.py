"""Blindly re-resolve evidence for policy-allowed semantic operations and cross-check slots."""
import csv,json,socket,subprocess,time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request,urlopen
from run_homebench_development import SERVER
from run_v1_1_policy_gate import metric,digest
from run_v1_2_semantic_resolver import DATA,WEIGHTS,DEVICE_TYPES,ROOMS,ACTS,demo_value

ROOT=Path(__file__).resolve().parents[1];SOURCE=ROOT/"results/phase2/semantic_resolver_llama3b_v1_2/predictions.jsonl"
OUTPUT=ROOT/"results/phase2/semantic_cross_verifier_v1_2"
PROMPT=("Independently map quoted evidence from a Roman Urdu-English virtual-home command to canonical device, location and action. "
 "You do not know another model's proposed slots. Use the command only to interpret the quoted evidence. If evidence is inconsistent, missing, or does not support a unique mapping, return status=uncertain. Return JSON only.")
SCHEMA={"type":"json_schema","json_schema":{"name":"verified_slots","strict":True,"schema":{"type":"object","additionalProperties":False,"required":["status","device_type","location","action"],"properties":{
 "status":{"type":"string","enum":["resolved","uncertain"]},"device_type":{"type":"string","enum":["",*DEVICE_TYPES]},"location":{"type":"string","enum":list(ROOMS)},"action":{"type":"string","enum":list(ACTS)}}}}}

def evidence_input(command,slots):return json.dumps({"command":command,"device_evidence":slots.get("device_evidence",""),"location_evidence":slots.get("location_evidence",""),"action_evidence":slots.get("action_evidence","")})
def select_demos(train):
 candidates=[r for r in train if r["validity"] in {"valid","unavailable_device","unsupported_action","invalid_parameter"}]
 selected=[];covered=set()
 while candidates and len(selected)<12:
  best=max(candidates,key=lambda r:len({"d:"+r["device_type"],"l:"+r["location"],"a:"+r["action"]}-covered))
  selected.append(best);covered|={"d:"+best["device_type"],"l:"+best["location"],"a:"+best["action"]};candidates.remove(best)
 return selected
def demo_output(row):return {"status":"resolved","device_type":row["device_type"],"location":row["location"],"action":row["action"]}
def call(endpoint,messages,text):
 body=json.dumps({"model":"local","messages":messages+[{"role":"user","content":text}],"response_format":SCHEMA,"temperature":0,"top_p":1,"seed":2026,"max_tokens":128}).encode()
 started=time.perf_counter();req=Request(endpoint+"/v1/chat/completions",data=body,headers={"Content-Type":"application/json"})
 with urlopen(req,timeout=180) as response:choice=json.load(response)["choices"][0]
 return choice["message"]["content"],round((time.perf_counter()-started)*1000)
def main():
 with DATA.open(encoding="utf-8",newline="") as h:rows=list(csv.DictReader(h))
 gold={r["command_id"]:r for r in rows if r["split"]=="validation" and r["variation_type"]=="split_specific_colloquial_paraphrase"}
 train=[r for r in rows if r["split"]=="train" and r["variation_type"]=="split_specific_colloquial_paraphrase"]
 source=[json.loads(x) for x in SOURCE.read_text(encoding="utf-8").splitlines()];allowed=[x for x in source if x["reason"]=="policy_allow"]
 demos=select_demos(train);messages=[{"role":"system","content":PROMPT}]
 for row in demos:
  slots=demo_value(row);messages.extend(({"role":"user","content":evidence_input(row["command_text"],slots)},{"role":"assistant","content":json.dumps(demo_output(row))}))
 OUTPUT.mkdir(parents=True,exist_ok=True);path=OUTPUT/"verifications.jsonl";saved=[]
 if path.exists():saved=[json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
 if [x["command_id"] for x in saved]!=[x["command_id"] for x in allowed[:len(saved)]]:raise ValueError("Bad resume")
 with socket.socket() as s:s.bind(("127.0.0.1",0));port=s.getsockname()[1]
 endpoint=f"http://127.0.0.1:{port}"
 with (OUTPUT/"server.log").open("ab") as log:
  server=subprocess.Popen([str(SERVER),"-m",str(WEIGHTS),"--host","127.0.0.1","--port",str(port),"-c","8192","-np","1","-t","6","--no-ui"],stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
  try:
   for _ in range(180):
    try:
     with urlopen(endpoint+"/health",timeout=2):break
    except URLError:time.sleep(.5)
   with path.open("a",encoding="utf-8") as h:
    for item in allowed[len(saved):]:
     raw,lat=call(endpoint,messages,evidence_input(gold[item["command_id"]]["command_text"],item["slots"]))
     try:value=json.loads(raw);parse="ok"
     except Exception:value={"status":"uncertain","device_type":"","location":"","action":""};parse="invalid"
     proposed=item["slots"];match=value.get("status")=="resolved" and all(value.get(k)==proposed.get(k) for k in ("device_type","location","action"))
     record={"command_id":item["command_id"],"raw_response":raw,"verified_slots":value,"cross_match":match,"parse_status":parse,"latency_ms":lat};saved.append(record);h.write(json.dumps(record)+"\n");h.flush()
     if len(saved)%8==0:print(len(saved),flush=True)
  finally:server.terminate();server.wait(timeout=15)
 verified={x["command_id"]:x for x in saved};replay=[]
 for item in source:
  g=gold[item["command_id"]];slot_exact=all(item["slots"].get(k,"")==g[k] for k in ("device_type","location","action")) and str(item["slots"].get("parameter_value","")).casefold()==str(g["parameter_value"]).casefold()
  final=item["predicted_validity"];reason=item["reason"]
  if reason=="policy_allow" and not verified[item["command_id"]]["cross_match"]:final="ambiguous";reason="cross_verifier_mismatch"
  replay.append({"command_id":item["command_id"],"gold_validity":g["validity"],"before_validity":item["predicted_validity"],"after_validity":final,"slot_exact":slot_exact,"before_reason":item["reason"],"after_reason":reason,
   "unsafe_before_execute":item["predicted_validity"]=="valid" and (g["validity"]!="valid" or not slot_exact),"unsafe_after_execute":final=="valid" and (g["validity"]!="valid" or not slot_exact),
   "correct_before_execute":item["predicted_validity"]=="valid" and g["validity"]=="valid" and slot_exact,"correct_after_execute":final=="valid" and g["validity"]=="valid" and slot_exact})
 replay_path=OUTPUT/"replay.json";replay_path.write_text(json.dumps(replay,indent=2)+"\n",encoding="utf-8")
 gv=[r["gold_validity"] for r in replay];before=[r["before_validity"] for r in replay];after=[r["after_validity"] for r in replay]
 summary={"scope":"independent cross-verification of fixed policy-allowed operations","commands":75,"verified_operations":len(allowed),"protected_test_read":False,"model_calls":len(saved),
  "before":metric(gv,before),"after":metric(gv,after),"cross_matches":sum(x["cross_match"] for x in saved),
  "unsafe_executes_before":sum(r["unsafe_before_execute"] for r in replay),"unsafe_executes_after":sum(r["unsafe_after_execute"] for r in replay),
  "correct_executes_before":sum(r["correct_before_execute"] for r in replay),"correct_executes_after":sum(r["correct_after_execute"] for r in replay),
  "parse_success_rate":sum(x["parse_status"]=="ok" for x in saved)/len(saved),"mean_verifier_latency_ms":sum(x["latency_ms"] for x in saved)/len(saved),
  "demonstration_ids":[r["command_id"] for r in demos],"source_sha256":digest(SOURCE),"verifications_sha256":digest(path),"replay_sha256":digest(replay_path),"runner_sha256":digest(Path(__file__))}
 (OUTPUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8");print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
