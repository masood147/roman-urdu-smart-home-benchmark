"""Freeze the 6,000-command diverse v1.2 candidate."""
import csv, hashlib, json
from pathlib import Path
from validate_v1_dataset import validate_file

ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/"data/v1_2"; CANDIDATE=DATA/"synthetic_commands_v1_2_candidate.csv"
SOURCE_MANIFEST=DATA/"synthetic_commands_v1_2_candidate_manifest.json"; OUTPUT=DATA/"frozen/synthetic_v1_2_freeze_1"
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    if OUTPUT.exists(): raise FileExistsError(OUTPUT)
    source=json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    if source["commands"]!=6000: raise ValueError("Unexpected candidate")
    errors=validate_file(CANDIDATE,True)
    if errors: raise ValueError("; ".join(errors[:10]))
    with CANDIDATE.open(encoding="utf-8",newline="") as h: reader=csv.DictReader(h);fields=reader.fieldnames;rows=list(reader)
    dev=[r for r in rows if r["split"] in {"train","validation"}]; test=[r for r in rows if r["split"]=="test"]
    if (len(dev),len(test))!=(5100,900): raise ValueError("Unexpected counts")
    if {r["semantic_group_id"] for r in dev}&{r["semantic_group_id"] for r in test}: raise ValueError("Group leakage")
    OUTPUT.mkdir(parents=True)
    for name,part in (("development_commands.csv",dev),("held_out_test_commands.csv",test)):
        with (OUTPUT/name).open("w",encoding="utf-8",newline="") as h:w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(part)
    manifest={"freeze_id":"synthetic-v1.2-freeze-1","status":"frozen_development_not_authorized",
        "candidate_sha256":digest(CANDIDATE),"source_manifest_sha256":digest(SOURCE_MANIFEST),
        "development":{"file":"development_commands.csv","commands":5100,"sha256":digest(OUTPUT/"development_commands.csv")},
        "held_out_test":{"file":"held_out_test_commands.csv","commands":900,"sha256":digest(OUTPUT/"held_out_test_commands.csv"),"locked":True},
        "test_paraphrase_family_unseen_during_development":True,"post_test_tuning_prohibited":True}
    (OUTPUT/"freeze_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8");print(json.dumps(manifest,indent=2))
if __name__=="__main__":main()
