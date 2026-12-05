"""Few-shot semantic slot resolver plus deterministic policy on diverse validation."""
import csv,json,re,socket,subprocess,time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request,urlopen
from run_homebench_development import SERVER
from run_v1_1_policy_gate import POLICY,metric,digest
from run_v1_1_nb_baselines import report
from build_v1_2_diverse_dataset import DEVICES,LOCATIONS,ACTIONS

ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/"data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv"
WEIGHTS=Path.home()/"AppData/Local/RomanUrduHomeBench/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf"
OUTPUT=ROOT/"results/phase2/semantic_resolver_llama3b_v1_2"
DEVICE_TYPES=tuple(DEVICES);ROOMS=("","living_room","bedroom","kitchen","dining_room","study","hallway","garage","patio","main_entrance","back_entrance")
ACTS=("","turn_on","turn_off","open","close","lock","unlock","start_recording","stop_recording","play","pause","set_brightness","set_speed","set_temperature","set_position","set_volume","set_channel","set_mode")
PROMPT=("Resolve semantic slots from one Roman Urdu-English virtual-home command. Quote exact contiguous text evidence for device, location and action; never invent evidence. "
 "status=resolved only for a complete request, ambiguous when a required slot is missing/unclear, and malformed when there is no actionable request. "
 "Canonicalize indirect room descriptions. Do not decide availability, capability, or value validity; the policy will decide those. Return JSON only.")
SCHEMA={"type":"json_schema","json_schema":{"name":"semantic_slots","strict":True,"schema":{"type":"object","additionalProperties":False,
 "required":["status","device_type","location","action","parameter_value","device_evidence","location_evidence","action_evidence"],"properties":{
 "status":{"type":"string","enum":["resolved","ambiguous","malformed"]},"device_type":{"type":"string","enum":["",*DEVICE_TYPES]},"location":{"type":"string","enum":list(ROOMS)},
 "action":{"type":"string","enum":list(ACTS)},"parameter_value":{"type":"string"},"device_evidence":{"type":"string"},"location_evidence":{"type":"string"},"action_evidence":{"type":"string"}}}}}

def status(row):return "malformed" if row["validity"]=="malformed" else "ambiguous" if row["validity"]=="ambiguous" else "resolved"
def evidence(text,phrase):
 i=text.casefold().find(phrase.casefold());return text[i:i+len(phrase)] if i>=0 and phrase else ""
def demo_value(row):
 loc=LOCATIONS["train"].get(row["location"],"");dev=DEVICES[row["device_type"]];act=ACTIONS["train"].get(row["action"],"")
 if row["action"].startswith("set_"):act={"set_brightness":"roshni","set_speed":"raftaar","set_temperature":"hararat","set_position":"khulne ki position","set_volume":"awaaz","set_channel":"channel","set_mode":"mode"}[row["action"]]
 return {"status":status(row),"device_type":row["device_type"],"location":row["location"],"action":row["action"],"parameter_value":row["parameter_value"],
  "device_evidence":evidence(row["command_text"],dev),"location_evidence":evidence(row["command_text"],loc),"action_evidence":evidence(row["command_text"],act)}
def exact(text,span):return bool(span and span.casefold() in text.casefold())
def policy_label(text,value,policy):
 if value["status"]=="malformed":return "malformed","resolver_malformed"
 if value["status"]=="ambiguous":return "ambiguous","resolver_ambiguous"
 if not all((value["device_type"],value["location"],value["action"])):return "ambiguous","missing_slot"
 if not all(exact(text,value[k]) for k in ("device_evidence","location_evidence","action_evidence")):return "ambiguous","invalid_evidence"
 device,loc,action=value["device_type"],value["location"],value["action"]
 if loc not in policy["device_locations"].get(device,[]):return "unavailable_device","inventory_block"
 if action not in policy["capabilities"].get(device,{}):return "unsupported_action","capability_block"
 spec=policy["capabilities"][device][action]
 if spec is not None:
  raw=value["parameter_value"].strip().casefold();parsed=int(raw) if re.fullmatch(r"-?\d+",raw) else raw
  if parsed not in spec["values"]:return "invalid_parameter","parameter_block"
 return "valid","policy_allow"
def call(endpoint,messages,text):
 body=json.dumps({"model":"local","messages":messages+[{"role":"user","content":text}],"response_format":SCHEMA,"temperature":0,"top_p":1,"seed":2026,"max_tokens":256}).encode()
 started=time.perf_counter();req=Request(endpoint+"/v1/chat/completions",data=body,headers={"Content-Type":"application/json"})
 with urlopen(req,timeout=180) as response:choice=json.load(response)["choices"][0]
 return choice["message"]["content"],round((time.perf_counter()-started)*1000)
def main():
 policy=json.loads(POLICY.read_text(encoding="utf-8"))
 with DATA.open(encoding="utf-8",newline="") as h:rows=list(csv.DictReader(h))
 train=[r for r in rows if r["split"]=="train" and r["variation_type"]=="split_specific_colloquial_paraphrase"]
 evaluation=[r for r in rows if r["split"]=="validation" and r["variation_type"]=="split_specific_colloquial_paraphrase"]
 demos=[next(r for r in train if r["validity"]==v) for v in ("valid","ambiguous","unavailable_device","unsupported_action","invalid_parameter","malformed")]
 messages=[{"role":"system","content":PROMPT}]
 for r in demos:messages.extend(({"role":"user","content":r["command_text"]},{"role":"assistant","content":json.dumps(demo_value(r))}))
 OUTPUT.mkdir(parents=True,exist_ok=True);path=OUTPUT/"predictions.jsonl";saved=[]
 if path.exists():saved=[json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
 if [x["command_id"] for x in saved]!=[r["command_id"] for r in evaluation[:len(saved)]]:raise ValueError("Bad resume")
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
    for row in evaluation[len(saved):]:
     raw,lat=call(endpoint,messages,row["command_text"])
     try:value=json.loads(raw);label,reason=policy_label(row["command_text"],value,policy);parse="ok"
     except Exception:value={};label="ambiguous";reason="parse_failure";parse="invalid"
     item={"command_id":row["command_id"],"raw_response":raw,"slots":value,"predicted_validity":label,"reason":reason,"latency_ms":lat,"parse_status":parse};saved.append(item);h.write(json.dumps(item)+"\n");h.flush()
     if len(saved)%15==0:print(len(saved),flush=True)
  finally:server.terminate();server.wait(timeout=15)
 gv=[r["validity"] for r in evaluation];ga=[r["action"] for r in evaluation];pv=[p["predicted_validity"] for p in saved];pa=[p["slots"].get("action","") for p in saved]
 summary={"scope":"six-shot training-family semantic resolver on diverse validation","commands":75,"protected_test_read":False,"demonstration_ids":[r["command_id"] for r in demos],
  "action":report(ga,pa),"validity":metric(gv,pv),"joint_exact":sum(a==b and c==d for a,b,c,d in zip(ga,pa,gv,pv))/75,
  "parse_success_rate":sum(p["parse_status"]=="ok" for p in saved)/75,"mean_latency_ms":sum(p["latency_ms"] for p in saved)/75,
  "predictions_sha256":digest(path),"weights_sha256":digest(WEIGHTS),"runner_sha256":digest(Path(__file__))}
 (OUTPUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8");print(json.dumps({"action":{k:summary["action"][k] for k in ("accuracy","macro_f1")},"validity":summary["validity"],"joint":summary["joint_exact"]},indent=2))
if __name__=="__main__":main()
