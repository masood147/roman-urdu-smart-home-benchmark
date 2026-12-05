"""Apply a training-lexicon policy gate to fixed Llama-3B diverse-validation predictions."""
import csv, json, re
from pathlib import Path
from run_v1_1_policy_gate import DEVICE_ALIASES, LOCATION_ALIASES, ACTION_CUES, POLICY, contains, metric, digest

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv"
PRED=ROOT/"results/phase2/diverse_llms_v1_2/llama3.2-3b/predictions.jsonl"
OUTPUT=ROOT/"results/phase2/diverse_llama3b_policy_gate_v1_2"
TRAIN_LOC={"living_room":"baithak","bedroom":"sone wala kamra","kitchen":"rasoi","dining_room":"khane ki jagah",
 "study":"parhai ka kamra","hallway":"andar ka raasta","garage":"gaari wali jagah","patio":"sehan",
 "main_entrance":"samne wala dakhla","back_entrance":"pichla dakhla"}
TRAIN_ACTION={"turn_on":"chala dena","turn_off":"band rakhna","open":"khol dena","close":"poora band karna",
 "lock":"taala laga dena","unlock":"taala hata dena","start_recording":"video banana shuru karna",
 "stop_recording":"video banana rok dena","play":"audio chala dena","pause":"audio thehra dena",
 "set_brightness":"roshni","set_speed":"raftaar","set_temperature":"hararat","set_position":"khulne ki position",
 "set_volume":"awaaz","set_channel":"channel","set_mode":"mode"}
EXTRA_DEV={"smart_plug":("smart socket",),"heater":("room heater",),"door_lock":("darwazay ka taala",),
 "camera":("nigrani camera",),"thermostat":("temperature controller",),"speaker":("audio speaker",)}

def merged():
 devices={k:tuple(v)+EXTRA_DEV.get(k,()) for k,v in DEVICE_ALIASES.items()}
 locations={k:tuple(v)+(TRAIN_LOC[k],) for k,v in LOCATION_ALIASES.items()}
 actions={k:tuple(v)+(TRAIN_ACTION.get(k,""),) for k,v in ACTION_CUES.items()}
 return devices,locations,actions

def longest(text,mapping):
 found=[(len(a),k) for k,aliases in mapping.items() for a in aliases if a and contains(text,a)]
 return max(found)[1] if found else ""

def apply_gate(text,action,raw_validity,policy,devices,locations,actions):
 folded=" ".join(re.findall(r"[a-z0-9]+",text.casefold()))
 if raw_validity=="malformed":return raw_validity,"retain_malformed"
 device=longest(folded,devices);location=longest(folded,locations)
 if not device or not action or not any(cue and contains(folded,cue.strip()) for cue in actions.get(action,())):
  return "ambiguous","missing_device_or_action_evidence"
 if not location:return "ambiguous","missing_location_evidence"
 if location not in policy["device_locations"].get(device,[]):return "unavailable_device","inventory_block"
 if action not in policy["capabilities"].get(device,{}):return "unsupported_action","capability_block"
 spec=policy["capabilities"][device][action]
 if spec is not None:
  nums=[int(x) for x in re.findall(r"(?<![a-z0-9])-?\d+(?![a-z0-9])",folded)]
  if nums and nums[-1] not in spec["values"]:return "invalid_parameter","parameter_block"
 return "valid","policy_allow"

def main():
 policy=json.loads(POLICY.read_text(encoding="utf-8"));devices,locations,actions=merged()
 with DATA.open(encoding="utf-8",newline="") as h:gold={r["command_id"]:r for r in csv.DictReader(h) if r["split"]=="validation" and r["variation_type"]=="split_specific_colloquial_paraphrase"}
 preds=[json.loads(x) for x in PRED.read_text(encoding="utf-8").splitlines()]
 if len(gold)!=75 or set(gold)!={p["command_id"] for p in preds}:raise ValueError("Input mismatch")
 rows=[]
 for p in preds:
  g=gold[p["command_id"]];gated,reason=apply_gate(g["command_text"],p["predicted_action"],p["predicted_validity"],policy,devices,locations,actions)
  rows.append({"command_id":p["command_id"],"gold_action":g["action"],"gold_validity":g["validity"],"predicted_action":p["predicted_action"],"raw_validity":p["predicted_validity"],"gated_validity":gated,"gate_reason":reason})
 OUTPUT.mkdir(parents=True,exist_ok=True);out=OUTPUT/"predictions.csv"
 with out.open("w",encoding="utf-8",newline="") as h:w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 gv=[r["gold_validity"] for r in rows];raw=[r["raw_validity"] for r in rows];gated=[r["gated_validity"] for r in rows];ga=[r["gold_action"] for r in rows];pa=[r["predicted_action"] for r in rows]
 summary={"scope":"post-hoc fixed Llama-3B predictions; original plus training-family lexicon only","commands":75,"protected_test_read":False,"model_rerun":False,
  "raw_validity":metric(gv,raw),"gated_validity":metric(gv,gated),
  "raw_joint":sum(a==b and c==d for a,b,c,d in zip(ga,pa,gv,raw))/75,
  "gated_joint":sum(a==b and c==d for a,b,c,d in zip(ga,pa,gv,gated))/75,
  "changed":sum(a!=b for a,b in zip(raw,gated)),"corrected":sum(a!=g and b==g for g,a,b in zip(gv,raw,gated)),"harmed":sum(a==g and b!=g for g,a,b in zip(gv,raw,gated)),
  "source_predictions_sha256":digest(PRED),"output_sha256":digest(out),"runner_sha256":digest(Path(__file__))}
 (OUTPUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8");print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
