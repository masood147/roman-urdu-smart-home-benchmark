"""Run four local compact LLMs on the 75 v1.2 diverse validation commands."""
import csv, json, socket, subprocess, time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from run_v1_1_nb_baselines import report, digest
from run_v1_1_policy_gate import metric
from run_homebench_development import SERVER

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv"
OUTPUT=ROOT/"results/phase2/diverse_llms_v1_2"
MODELS={
 "qwen2.5-0.5b":ROOT/"models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf",
 "llama3.2-1b":ROOT/"models/llm/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
 "qwen2.5-3b":ROOT/"models/llm/qwen2.5-3b-instruct-q4_k_m.gguf",
 "llama3.2-3b":Path.home()/"AppData/Local/RomanUrduHomeBench/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf"}
ACTIONS=("","turn_on","turn_off","open","close","lock","unlock","start_recording","stop_recording","play","pause","set_brightness","set_speed","set_temperature","set_position","set_volume","set_channel","set_mode")
VALIDITY=("valid","ambiguous","unavailable_device","unsupported_action","invalid_parameter","malformed")
PROMPT=("Classify one Roman Urdu-English virtual smart-home command. Return JSON only with action and validity. "
 "Action must be the requested action or empty if no action is identifiable. Validity: valid for a complete supported request; "
 "ambiguous if device, room, or action is missing/unclear; unavailable_device if that device is absent from the named room; "
 "unsupported_action if the device cannot do the action; invalid_parameter for an invalid value; malformed if no actionable request exists.")
SCHEMA={"type":"json_schema","json_schema":{"name":"classification","strict":True,"schema":{"type":"object","additionalProperties":False,"required":["action","validity"],"properties":{"action":{"type":"string","enum":list(ACTIONS)},"validity":{"type":"string","enum":list(VALIDITY)}}}}}

def call(endpoint,text):
 body=json.dumps({"model":"local","messages":[{"role":"system","content":PROMPT},{"role":"user","content":text}],"response_format":SCHEMA,"temperature":0,"top_p":1,"seed":2026,"max_tokens":64}).encode()
 started=time.perf_counter();req=Request(endpoint+"/v1/chat/completions",data=body,headers={"Content-Type":"application/json"})
 with urlopen(req,timeout=120) as response: choice=json.load(response)["choices"][0]
 return choice["message"]["content"],round((time.perf_counter()-started)*1000)

def run_model(name,weights,rows):
 folder=OUTPUT/name;folder.mkdir(parents=True,exist_ok=True);path=folder/"predictions.jsonl";saved=[]
 if path.exists():saved=[json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
 if [x["command_id"] for x in saved]!=[r["command_id"] for r in rows[:len(saved)]]:raise ValueError("Bad resume prefix")
 with socket.socket() as s:s.bind(("127.0.0.1",0));port=s.getsockname()[1]
 endpoint=f"http://127.0.0.1:{port}"
 with (folder/"server.log").open("ab") as log:
  server=subprocess.Popen([str(SERVER),"-m",str(weights),"--host","127.0.0.1","--port",str(port),"-c","4096","-np","1","-t","6","--no-ui"],stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
  try:
   for _ in range(180):
    if server.poll() is not None:raise RuntimeError(f"{name} server exited")
    try:
     with urlopen(endpoint+"/health",timeout=2):break
    except URLError:time.sleep(.5)
   else:raise RuntimeError("Server timeout")
   with path.open("a",encoding="utf-8") as h:
    for row in rows[len(saved):]:
     raw,latency=call(endpoint,row["command_text"])
     try:value=json.loads(raw);action=value["action"];validity=value["validity"];status="ok"
     except Exception:action=validity="";status="invalid"
     item={"command_id":row["command_id"],"raw_response":raw,"predicted_action":action,"predicted_validity":validity,"parse_status":status,"latency_ms":latency}
     saved.append(item);h.write(json.dumps(item)+"\n");h.flush()
     if len(saved)%15==0:print(name,len(saved),flush=True)
  finally:server.terminate();server.wait(timeout=15)
 return saved,path

def main():
 with DATA.open(encoding="utf-8",newline="") as h:rows=[r for r in csv.DictReader(h) if r["split"]=="validation" and r["variation_type"]=="split_specific_colloquial_paraphrase"]
 if len(rows)!=75:raise ValueError("Expected 75 diverse validation rows")
 OUTPUT.mkdir(parents=True,exist_ok=True);results={}
 for name,weights in MODELS.items():
  if not weights.is_file():raise FileNotFoundError(weights)
  pred,path=run_model(name,weights,rows);ga=[r["action"] for r in rows];gv=[r["validity"] for r in rows];pa=[p["predicted_action"] for p in pred];pv=[p["predicted_validity"] for p in pred]
  results[name]={"action":report(ga,pa),"validity":metric(gv,pv),"joint_exact_match":sum(a==b and c==d for a,b,c,d in zip(ga,pa,gv,pv))/len(rows),"parse_success_rate":sum(p["parse_status"]=="ok" for p in pred)/len(rows),"mean_latency_ms":sum(p["latency_ms"] for p in pred)/len(rows),"weights_sha256":digest(weights),"predictions_sha256":digest(path)}
  print(name,{"action_f1":round(results[name]["action"]["macro_f1"],4),"validity_f1":round(results[name]["validity"]["macro_f1"],4),"joint":round(results[name]["joint_exact_match"],4)},flush=True)
 summary={"scope":"zero-shot JSON-constrained local LLM comparison on v1.2 diverse validation family","commands":75,"protected_test_read":False,"prompt":PROMPT,"schema":SCHEMA,"models":results,"runner_sha256":digest(Path(__file__))}
 (OUTPUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":main()
