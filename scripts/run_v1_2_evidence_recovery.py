"""Replay fixed semantic slots with conservative ordered-fuzzy evidence recovery."""
import csv,json,re
from difflib import SequenceMatcher
from pathlib import Path
from run_v1_1_policy_gate import POLICY,DEVICE_ALIASES,metric,digest
from build_v1_2_diverse_dataset import DEVICES
from run_v1_2_semantic_resolver import DATA,policy_label

ROOT=Path(__file__).resolve().parents[1];SOURCE=ROOT/"results/phase2/semantic_resolver_llama3b_v1_2/predictions.jsonl"
OUTPUT=ROOT/"results/phase2/semantic_evidence_recovery_v1_2"
DEVICE_MAP={alias.casefold():kind for kind,aliases in DEVICE_ALIASES.items() for alias in aliases}
DEVICE_MAP.update({alias.casefold():kind for kind,alias in DEVICES.items()})

def tokens(text):return re.findall(r"[a-z0-9]+",text.casefold())
def similar(a,b):return a==b or (len(a)>=4 and len(b)>=4 and SequenceMatcher(None,a,b).ratio()>=.8)
def ordered_fuzzy_span(text,span):
 source=tokens(text);query=tokens(span)
 if not query:return False
 position=0
 for wanted in query:
  for index in range(position,len(source)):
   if similar(wanted,source[index]):position=index+1;break
  else:return False
 return True
def device_consistent(slot,evidence):
 folded=" ".join(tokens(evidence));matches={kind for alias,kind in DEVICE_MAP.items() if re.search(r"(?<![a-z0-9])"+re.escape(alias)+r"(?![a-z0-9])",folded)}
 return bool(matches) and matches=={slot}
def relaxed_label(text,value,policy):
 if value.get("status")=="malformed":return "malformed","resolver_malformed"
 if value.get("status")=="ambiguous":return "ambiguous","resolver_ambiguous"
 if not all(value.get(k) for k in ("device_type","location","action")):return "ambiguous","missing_slot"
 if not device_consistent(value["device_type"],value.get("device_evidence","")):return "ambiguous","device_evidence_mismatch"
 if not all(ordered_fuzzy_span(text,value.get(k,"")) for k in ("device_evidence","location_evidence","action_evidence")):return "ambiguous","unrecovered_evidence"
 device,loc,action=value["device_type"],value["location"],value["action"]
 if loc not in policy["device_locations"].get(device,[]):return "unavailable_device","inventory_block"
 if action not in policy["capabilities"].get(device,{}):return "unsupported_action","capability_block"
 spec=policy["capabilities"][device][action]
 if spec is not None:
  raw=value.get("parameter_value","").strip().casefold();parsed=int(raw) if re.fullmatch(r"-?\d+",raw) else raw
  if parsed not in spec["values"]:return "invalid_parameter","parameter_block"
 return "valid","policy_allow"
def param(value):
 raw=str(value).strip().casefold();return int(raw) if re.fullmatch(r"-?\d+",raw) else raw
def slot_exact(gold,slots):
 return (slots.get("device_type","")==gold["device_type"] and slots.get("location","")==gold["location"] and slots.get("action","")==gold["action"] and param(slots.get("parameter_value",""))==param(gold["parameter_value"]))
def main():
 policy=json.loads(POLICY.read_text(encoding="utf-8"))
 with DATA.open(encoding="utf-8",newline="") as h:gold={r["command_id"]:r for r in csv.DictReader(h) if r["split"]=="validation" and r["variation_type"]=="split_specific_colloquial_paraphrase"}
 source=[json.loads(x) for x in SOURCE.read_text(encoding="utf-8").splitlines()];rows=[]
 for item in source:
  g=gold[item["command_id"]];strict,_=policy_label(g["command_text"],item["slots"],policy);relaxed,reason=relaxed_label(g["command_text"],item["slots"],policy);exact=slot_exact(g,item["slots"])
  rows.append({"command_id":item["command_id"],"gold_action":g["action"],"predicted_action":item["slots"].get("action",""),
   "gold_validity":g["validity"],"strict_validity":strict,"relaxed_validity":relaxed,"relaxed_reason":reason,"slot_exact":exact,
   "unsafe_strict_execute":strict=="valid" and (g["validity"]!="valid" or not exact),
   "unsafe_relaxed_execute":relaxed=="valid" and (g["validity"]!="valid" or not exact)})
 OUTPUT.mkdir(parents=True,exist_ok=True);out=OUTPUT/"replay.json";out.write_text(json.dumps(rows,indent=2)+"\n",encoding="utf-8")
 gv=[r["gold_validity"] for r in rows];strict=[r["strict_validity"] for r in rows];relaxed=[r["relaxed_validity"] for r in rows]
 invalid=[r for r in rows if next(x for x in source if x["command_id"]==r["command_id"])["reason"]=="invalid_evidence"]
 summary={"scope":"post-hoc fixed-slot general ordered-fuzzy evidence replay","commands":75,"protected_test_read":False,
  "strict":metric(gv,strict),"relaxed":metric(gv,relaxed),
  "strict_joint_action_validity":sum(r["gold_action"]==r["predicted_action"] and r["gold_validity"]==r["strict_validity"] for r in rows)/len(rows),
  "relaxed_joint_action_validity":sum(r["gold_action"]==r["predicted_action"] and r["gold_validity"]==r["relaxed_validity"] for r in rows)/len(rows),
  "slot_exact_commands":sum(r["slot_exact"] for r in rows),
  "unsafe_strict_executes":sum(r["unsafe_strict_execute"] for r in rows),"unsafe_relaxed_executes":sum(r["unsafe_relaxed_execute"] for r in rows),
  "new_unsafe_executes_from_recovery":sum(r["unsafe_relaxed_execute"] and not r["unsafe_strict_execute"] for r in rows),
  "invalid_evidence_cases":len(invalid),"invalid_evidence_changed":sum(r["strict_validity"]!=r["relaxed_validity"] for r in invalid),
  "invalid_evidence_corrected":sum(r["strict_validity"]!=r["gold_validity"] and r["relaxed_validity"]==r["gold_validity"] for r in invalid),
  "source_sha256":digest(SOURCE),"replay_sha256":digest(out),"runner_sha256":digest(Path(__file__))}
 (OUTPUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8");print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
