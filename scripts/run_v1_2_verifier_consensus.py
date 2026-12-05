"""Compare same-model, heterogeneous, and dual-verifier consensus on fixed outputs."""
import json
from pathlib import Path
from run_v1_1_policy_gate import metric,digest

ROOT=Path(__file__).resolve().parents[1]
LLAMA=ROOT/"results/phase2/semantic_np_cross_verifier_v1_2"
QWEN=ROOT/"results/phase2/semantic_np_cross_verifier_qwen3b_v1_2"
OUTPUT=ROOT/"results/phase2/semantic_verifier_consensus_v1_2"

def main():
 llama_replay=json.loads((LLAMA/"replay.json").read_text(encoding="utf-8"));qwen_replay=json.loads((QWEN/"replay.json").read_text(encoding="utf-8"))
 llama_v={json.loads(x)["command_id"]:json.loads(x) for x in (LLAMA/"verifications.jsonl").read_text(encoding="utf-8").splitlines()}
 qwen_v={json.loads(x)["command_id"]:json.loads(x) for x in (QWEN/"verifications.jsonl").read_text(encoding="utf-8").splitlines()}
 if [r["command_id"] for r in llama_replay]!=[r["command_id"] for r in qwen_replay]:raise ValueError("Replay mismatch")
 rows=[]
 for base,qrow in zip(llama_replay,qwen_replay,strict=True):
  command_id=base["command_id"];before=base["before_validity"]
  dual=before
  if before=="valid" and not (llama_v[command_id]["cross_match"] and qwen_v[command_id]["cross_match"]):dual="ambiguous"
  rows.append({"command_id":command_id,"gold_validity":base["gold_validity"],"slot_exact":base["slot_exact"],"before":before,
   "llama":base["after_validity"],"qwen":qrow["after_validity"],"dual":dual})
 def summarize(field):
  gold=[r["gold_validity"] for r in rows];pred=[r[field] for r in rows]
  return {**metric(gold,pred),"unsafe_executes":sum(r[field]=="valid" and (r["gold_validity"]!="valid" or not r["slot_exact"]) for r in rows),
   "correct_executes":sum(r[field]=="valid" and r["gold_validity"]=="valid" and r["slot_exact"] for r in rows),
   "executions":sum(r[field]=="valid" for r in rows)}
 OUTPUT.mkdir(parents=True,exist_ok=True);replay=OUTPUT/"replay.json";replay.write_text(json.dumps(rows,indent=2)+"\n",encoding="utf-8")
 summary={"scope":"fixed-output verifier consensus comparison","commands":75,"protected_test_read":False,
  "unverified_semantic_policy":summarize("before"),"llama_verifier":summarize("llama"),"qwen_verifier":summarize("qwen"),"dual_consensus":summarize("dual"),
  "llama_verifications_sha256":digest(LLAMA/"verifications.jsonl"),"qwen_verifications_sha256":digest(QWEN/"verifications.jsonl"),"replay_sha256":digest(replay),"runner_sha256":digest(Path(__file__))}
 (OUTPUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8");print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
