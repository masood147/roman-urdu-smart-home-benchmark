"""Measure whether v1.2 train paraphrases improve held-out paraphrase-family generalization."""
import csv, json
from pathlib import Path
from run_v1_1_nb_baselines import MultinomialNB, words, report, digest

ROOT=Path(__file__).resolve().parents[1]
V11=ROOT/"data/v1_1/frozen/synthetic_v1_1_freeze_1/development_commands.csv"
V12=ROOT/"data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv"
OUTPUT=ROOT/"results/phase2/diversity_ablation_v1_2"

def read(path):
    with path.open(encoding="utf-8",newline="") as h:return list(csv.DictReader(h))

def evaluate(train,evaluation,prefix,records):
    predictions={}
    metrics={}
    for target in ("action","validity"):
        model=MultinomialNB().fit([r["command_text"] for r in train],[r[target] for r in train],words)
        predicted=model.predict([r["command_text"] for r in evaluation]);predictions[target]=predicted
        metrics[target]=report([r[target] for r in evaluation],predicted)
        for row,value in zip(evaluation,predicted,strict=True):records[row["command_id"]][f"{prefix}_{target}"]=value
    metrics["joint_exact_match"]=sum(a==r["action"] and v==r["validity"] for r,a,v in zip(evaluation,predictions["action"],predictions["validity"],strict=True))/len(evaluation)
    return metrics

def main():
    v11=read(V11);v12=read(V12)
    train11=[r for r in v11 if r["split"]=="train"]
    train12=[r for r in v12 if r["split"]=="train"]
    validation=[r for r in v12 if r["split"]=="validation"]
    diverse=[r for r in validation if r["variation_type"]=="split_specific_colloquial_paraphrase"]
    base=[r for r in validation if r["variation_type"]!="split_specific_colloquial_paraphrase"]
    if (len(train11),len(train12),len(base),len(diverse))!=(3850,4200,825,75):raise ValueError("Unexpected split")
    records={r["command_id"]:{"command_id":r["command_id"],"semantic_group_id":r["semantic_group_id"],"command_text":r["command_text"],"gold_action":r["action"],"gold_validity":r["validity"]} for r in diverse}
    report_data={"scope":"development-only diversity augmentation ablation","protected_test_read":False,
        "v1_1_train_commands":len(train11),"v1_2_train_commands":len(train12),"evaluation_commands":len(diverse),
        "evaluation_groups":len({r["semantic_group_id"] for r in diverse}),
        "v1_1_train_on_diverse_validation":evaluate(train11,diverse,"v11",records),
        "v1_2_train_on_diverse_validation":evaluate(train12,diverse,"v12",records)}
    # Confirm that augmentation does not materially destroy the original validation family.
    scratch={r["command_id"]:{"command_id":r["command_id"]} for r in base}
    report_data["v1_2_train_on_base_validation"]=evaluate(train12,base,"v12",scratch)
    OUTPUT.mkdir(parents=True,exist_ok=True);pred=OUTPUT/"diverse_validation_predictions.csv"
    with pred.open("w",encoding="utf-8",newline="") as h:w=csv.DictWriter(h,fieldnames=next(iter(records.values())).keys());w.writeheader();w.writerows(records.values())
    report_data.update({"v1_1_development_sha256":digest(V11),"v1_2_development_sha256":digest(V12),"predictions_sha256":digest(pred),"runner_sha256":digest(Path(__file__))})
    (OUTPUT/"summary.json").write_text(json.dumps(report_data,indent=2)+"\n",encoding="utf-8")
    for key in ("v1_1_train_on_diverse_validation","v1_2_train_on_diverse_validation","v1_2_train_on_base_validation"):
        m=report_data[key];print(key,{"action_f1":round(m["action"]["macro_f1"],4),"validity_f1":round(m["validity"]["macro_f1"],4),"joint":round(m["joint_exact_match"],4)})
if __name__=="__main__":main()
