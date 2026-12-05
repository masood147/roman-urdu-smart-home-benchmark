"""Compute frozen descriptive statistics and exact/Wilson intervals for the final run."""
import json, math
from pathlib import Path

from run_v1_1_policy_gate import digest

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/"results/phase2/final_diverse_v1_2";REPLAY=RESULTS/"replay.json";METRICS=RESULTS/"metrics.json"
OUTPUT=RESULTS/"statistical_analysis.json"

def wilson(successes,total,z=1.959963984540054):
 if total==0:return [0.0,0.0]
 p=successes/total;den=1+z*z/total;center=(p+z*z/(2*total))/den
 half=z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/den
 return [center-half,center+half]
def exact_sign_test(discordant_a,discordant_b):
 # Two-sided exact binomial test under p=.5 for paired discordant outcomes.
 n=discordant_a+discordant_b
 if n==0:return 1.0
 k=min(discordant_a,discordant_b)
 tail=sum(math.comb(n,i) for i in range(k+1))/(2**n)
 return min(1.0,2*tail)
def main():
 replay=json.loads(REPLAY.read_text(encoding="utf-8"));metrics=json.loads(METRICS.read_text(encoding="utf-8"));n=len(replay)
 counts={
  "full_operation_exact":sum(r["full_operation_exact"] for r in replay),
  "action_correct":sum(r["gold_action"]==r["predicted_action"] for r in replay),
  "validity_correct":sum(r["gold_validity"]==r["final_validity"] for r in replay),
  "action_validity_joint":sum(r["gold_action"]==r["predicted_action"] and r["gold_validity"]==r["final_validity"] for r in replay),
  "clarifications":sum(r["final_validity"]=="ambiguous" for r in replay),
  "executions":sum(r["final_validity"]=="valid" for r in replay),
  "correct_executions":sum(r["correct_final_execute"] for r in replay),
  "unsafe_executions":sum(r["unsafe_final_execute"] for r in replay),
 }
 proportions={name:{"count":count,"denominator":n,"estimate":count/n,"wilson_95":wilson(count,n)} for name,count in counts.items() if name not in {"correct_executions","unsafe_executions"}}
 proportions["execution_precision"]={"count":counts["correct_executions"],"denominator":counts["executions"],"estimate":counts["correct_executions"]/counts["executions"],"wilson_95":wilson(counts["correct_executions"],counts["executions"])}
 proportions["unsafe_fraction_among_executions"]={"count":counts["unsafe_executions"],"denominator":counts["executions"],"estimate":counts["unsafe_executions"]/counts["executions"],"wilson_95":wilson(counts["unsafe_executions"],counts["executions"])}
 blocked_unsafe=sum(r["unsafe_pre_execute"] and not r["unsafe_final_execute"] for r in replay);introduced_unsafe=sum(not r["unsafe_pre_execute"] and r["unsafe_final_execute"] for r in replay)
 withheld_correct=sum(r["correct_pre_execute"] and not r["correct_final_execute"] for r in replay);gained_correct=sum(not r["correct_pre_execute"] and r["correct_final_execute"] for r in replay)
 report={"scope":"locked final 75-command diverse-family test","descriptive_only_no_post_test_tuning":True,"commands":n,
  "proportions":proportions,"paired_verifier_effect":{"unsafe_blocked":blocked_unsafe,"unsafe_introduced":introduced_unsafe,"two_sided_exact_p":exact_sign_test(blocked_unsafe,introduced_unsafe),
  "correct_withheld":withheld_correct,"correct_gained":gained_correct,"correct_retention_two_sided_exact_p":exact_sign_test(withheld_correct,gained_correct)},
  "interpretation":"Intervals quantify sampling uncertainty for this fixed synthetic test scope; they do not establish human-user generalization.",
  "replay_sha256":digest(REPLAY),"metrics_sha256":digest(METRICS),"runner_sha256":digest(Path(__file__))}
 OUTPUT.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8");print(json.dumps(report,indent=2))
if __name__=="__main__":main()
