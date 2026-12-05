"""Add one split-specific colloquial paraphrase per semantic group to v1.1."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from scripts.validate_v1_dataset import validate_file

BASE = ROOT / "data/v1_1/synthetic_commands_v1_1_candidate.csv"
BASE_MANIFEST = ROOT / "data/v1_1/synthetic_commands_v1_1_candidate_manifest.json"
SCHEMA = ROOT / "data/v1_0/collection_schema.json"
OUTPUT_DIR = ROOT / "data/v1_2"
OUTPUT = OUTPUT_DIR / "synthetic_commands_v1_2_candidate.csv"
MANIFEST = OUTPUT_DIR / "synthetic_commands_v1_2_candidate_manifest.json"

DEVICES = {"light": "batti", "fan": "pankha", "smart_plug": "smart socket", "curtain": "parda",
    "air_conditioner": "AC", "heater": "room heater", "television": "TV", "door_lock": "darwazay ka taala",
    "camera": "nigrani camera", "thermostat": "temperature controller", "speaker": "audio speaker"}
LOCATIONS = {
    "train": {"living_room":"baithak", "bedroom":"sone wala kamra", "kitchen":"rasoi", "dining_room":"khane ki jagah",
        "study":"parhai ka kamra", "hallway":"andar ka raasta", "garage":"gaari wali jagah", "patio":"sehan",
        "main_entrance":"samne wala dakhla", "back_entrance":"pichla dakhla"},
    "validation": {"living_room":"mehmaan wala kamra", "bedroom":"jis kamray mein sotay hain", "kitchen":"jahan khana pakta hai",
        "dining_room":"jahan khana khatay hain", "study":"kitabon wala kamra", "hallway":"kamron ke darmiyan raasta",
        "garage":"jahan gaari khari hoti hai", "patio":"khula sehan", "main_entrance":"ghar ka samnay wala darwaza",
        "back_entrance":"ghar ka peechay wala darwaza"},
    "test": {"living_room":"ghar ki baithak", "bedroom":"raat ko sone wali jagah", "kitchen":"khana banane wali jagah",
        "dining_room":"khana khane wala hissa", "study":"parhne likhne wali jagah", "hallway":"andar guzarnay wali jagah",
        "garage":"car park karne wali jagah", "patio":"bahar wala sehan", "main_entrance":"ghar mein anay ka bara darwaza",
        "back_entrance":"ghar ka pichwara darwaza"}}
ACTIONS = {
    "train": {"turn_on":"chala dena", "turn_off":"band rakhna", "open":"khol dena", "close":"poora band karna",
        "lock":"taala laga dena", "unlock":"taala hata dena", "start_recording":"video banana shuru karna",
        "stop_recording":"video banana rok dena", "play":"audio chala dena", "pause":"audio thehra dena"},
    "validation": {"turn_on":"active kar dena", "turn_off":"chalta hua rok dena", "open":"khol ke rakhna", "close":"lapait ke rakhna",
        "lock":"mehfooz karke taala lagana", "unlock":"taala khol ke rakhna", "start_recording":"nigrani record karna shuru karna",
        "stop_recording":"nigrani record karna rokna", "play":"gaana laga dena", "pause":"gaana filhal rokna"},
    "test": {"turn_on":"kaam par laga dena", "turn_off":"kaam se hata dena", "open":"khula kar dena", "close":"band kar dena",
        "lock":"secure kar dena", "unlock":"lock hata dena", "start_recording":"recording chala dena",
        "stop_recording":"recording se rok dena", "play":"awaaz chala dena", "pause":"awaaz hold kar dena"}}


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def action_phrase(row, split):
    action, value = row["action"], row["parameter_value"]
    if action in ACTIONS[split]: return ACTIONS[split][action]
    noun = {"set_brightness":"roshni", "set_speed":"raftaar", "set_temperature":"hararat",
            "set_position":"khulne ki position", "set_volume":"awaaz", "set_channel":"channel",
            "set_mode":"mode"}.get(action, "")
    endings = {"train":"par rakh dena", "validation":"kar ke set karna", "test":"pe jama dena"}
    return f"{noun} {value} {endings[split]}" if action else ""


def paraphrase(row):
    split=row["split"]; device=DEVICES[row["device_type"]]; location=LOCATIONS[split].get(row["location"], "")
    action=action_phrase(row,split)
    if row["validity"]=="malformed":
        number=int(row["semantic_group_id"].rsplit("_",1)[1])
        first=("waisay","shayad","acha","dekho","suno","khair","matlab","bas")[number % 8]
        second=("filhal","abhi","phir","kabhi","zara")[number % 5]
        return {"train":f"{first} {device} ka pata nahi {second} kuch karna tha rehne do",
                "validation":f"{first} {device} wali baat thi {second} magar kya thi samajh nahi aa raha",
                "test":f"{first} shayad {device} phir {second} kuch aur bas choro"}[split]
    if location and action: core=f"{location} mein jo {device} hai usay {action}"
    elif location: core=f"{location} wala {device}, bas itni si baat"
    elif action: core=f"kisi {device} ko {action}, pehle pooch lena konsa"
    else: core=f"{device} ka kuch karna hai magar detail yaad nahi"
    wrappers={"train":f"zara {core}", "validation":f"meri baat suno, {core} please",
              "test":f"jab mumkin ho to {core}, theek"}
    return wrappers[split]


def main():
    schema=json.loads(SCHEMA.read_text(encoding="utf-8"))
    with BASE.open(encoding="utf-8",newline="") as h: base=list(csv.DictReader(h))
    if len(base)!=5500: raise ValueError("Unexpected v1.1 base")
    representatives={}
    for row in base: representatives.setdefault(row["semantic_group_id"],row)
    added=[]
    for row in representatives.values():
        new=dict(row); new["command_id"]=f"v1_2_div_{len(added)+1:04d}"; new["command_text"]=paraphrase(row)
        new["variation_type"]="split_specific_colloquial_paraphrase"; new["code_mixing"]="roman_urdu_english"
        new["source_lineage"]=f"synthetic_v1_2_{row['semantic_group_id']}"; added.append(new)
    # Align all lineage identifiers within a group so leakage validation remains meaningful.
    rows=[]
    for row in base:
        item=dict(row); item["command_id"]=item["command_id"].replace("v1_1_","v1_2_")
        item["source_lineage"]=f"synthetic_v1_2_{item['semantic_group_id']}"; rows.append(item)
    rows.extend(added)
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    with OUTPUT.open("w",encoding="utf-8",newline="") as h:
        w=csv.DictWriter(h,fieldnames=schema["columns"]);w.writeheader();w.writerows(rows)
    errors=validate_file(OUTPUT,require_adjudicated=True)
    if errors: raise ValueError("v1.2 validation failed: "+"; ".join(errors[:10]))
    manifest={"dataset_version":"1.2","status":"synthetic_candidate_not_test_authorized","commands":len(rows),
        "semantic_groups":500,"base_variants_per_group":11,"diverse_paraphrases":500,
        "split_counts":{s:sum(r["split"]==s for r in rows) for s in ("train","validation","test")},
        "paraphrase_split_counts":{s:sum(r["split"]==s for r in added) for s in ("train","validation","test")},
        "source_claim":"researcher-authored controlled synthetic benchmark with AI-authored colloquial paraphrases",
        "real_participant_commands":0,"human_participant_claims_allowed":False,"test_locked":True,
        "base_sha256":digest(BASE),"builder_sha256":digest(Path(__file__))}
    MANIFEST.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(manifest,indent=2))


if __name__=="__main__": main()
