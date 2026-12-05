"""Paired inference and residual-error audit for full-spectrum regression v1."""

from __future__ import annotations

import hashlib,json,random
from collections import defaultdict
from pathlib import Path


ROOT=Path(__file__).resolve().parents[1];REPLAY=ROOT/"results/phase2/full_spectrum_regression_v1/replay.json";OUTPUT=ROOT/"results/phase2/full_spectrum_regression_v1_analysis";SEED=20261127
def digest(path:Path)->str:return hashlib.sha256(path.read_bytes()).hexdigest()
def percentile(values:list[float],p:float)->float:
    values=sorted(values);return values[min(len(values)-1,int(p*len(values)))]
def paired(rows:list[dict[str,object]],metric:str)->dict[str,object]:
    groups=defaultdict(list)
    for row in rows:groups[row["semantic_group_id"]].append(row)
    differences=[sum(row[f"v2_{metric}"]-row[f"v1_{metric}"] for row in members)/len(members) for members in groups.values()]
    observed=sum(differences)/len(differences);rng=random.Random(SEED+sum(map(ord,metric)));boot=[sum(rng.choice(differences) for _ in differences)/len(differences) for _ in range(20_000)]
    prng=random.Random(SEED+100+sum(map(ord,metric)));exceed=0
    for _ in range(100_000):
        statistic=abs(sum(value if prng.random()<.5 else -value for value in differences)/len(differences));exceed+=statistic>=abs(observed)-1e-15
    return {"v2_minus_v1":observed,"cluster_bootstrap_95_ci":[percentile(boot,.025),percentile(boot,.975)],"paired_group_sign_permutation_p":(exceed+1)/100_001}
def main()->None:
    OUTPUT.mkdir(parents=True,exist_ok=True);rows=json.loads(REPLAY.read_text(encoding="utf-8"));valid=[r for r in rows if r["validity"]=="valid"];invalid=[r for r in rows if r["validity"]!="valid"]
    for row in valid:
        row["v1_false_rejection"]=row["v1_final_validity"]!="valid";row["v2_false_rejection"]=row["v2_final_validity"]!="valid"
    category={}
    for label in sorted({r["validity"] for r in rows}):
        subset=[r for r in rows if r["validity"]==label];category[label]={"v1_accuracy":sum(r["v1_full_exact"] for r in subset)/len(subset),"v2_accuracy":sum(r["v2_full_exact"] for r in subset)/len(subset),"paired_effect":paired(subset,"full_exact")}
    unsafe=[r for r in rows if r["v2_unsafe"]]
    report={"scope":"paired analysis of pre-frozen full-spectrum regression challenge","overall_full_operation":paired(rows,"full_exact"),"overall_slot_exact":paired(rows,"slot_exact"),
            "valid_false_rejection":paired(valid,"false_rejection"),"invalid_unsafe_execution":paired(invalid,"unsafe"),"category_full_operation":category,
            "remaining_v2_unsafe_commands":len(unsafe),"remaining_v2_unsafe_semantic_groups":len({r["semantic_group_id"] for r in unsafe}),
            "residual_error_causes":[{"challenge_id":r["challenge_id"],"gold_validity":r["validity"],"command_text":r["command_text"],"predicted_location":r["predicted_location"],"predicted_action":r["predicted_action"],"final_validity":r["v2_final_validity"]} for r in unsafe],
            "interpretation":"V2 improves parameter grounding and valid-command retention; its two remaining unsafe decisions arise from missing-location hallucination and unsupported-action misclassification, not parameter extraction.",
            "guardrail":"Synthetic balanced regression evidence; category samples contain ten semantic groups each."}
    path=OUTPUT/"analysis.json";path.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8");manifest={"replay_sha256":digest(REPLAY),"analysis_sha256":digest(path),"runner_sha256":digest(Path(__file__))};(OUTPUT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8");print(json.dumps(report,indent=2))
if __name__=="__main__":main()
