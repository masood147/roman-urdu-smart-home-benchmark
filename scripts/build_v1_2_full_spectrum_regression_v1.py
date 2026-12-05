"""Build and freeze a balanced full-spectrum regression challenge."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "config/grounded_char_svm_policy_v1_candidate.json"
V2 = ROOT / "config/grounded_char_svm_policy_v2_candidate.json"
TRAIN = ROOT / "data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv"
PRIOR = [ROOT / "data/v1_2/diagnostics/targeted_safety_challenge_v1/commands.csv", ROOT / "data/v1_2/diagnostics/targeted_safety_challenge_v2/commands.csv"]
OUT = ROOT / "data/v1_2/diagnostics/full_spectrum_regression_v1"
DATA = OUT / "commands.csv"


def digest(path: Path) -> str: return hashlib.sha256(path.read_bytes()).hexdigest()
def act(action: str, value: object) -> str:
    basic = {"turn_on":"on", "turn_off":"off", "open":"open", "close":"close", "lock":"lock", "unlock":"unlock", "start_recording":"recording start", "stop_recording":"recording stop", "play":"play", "pause":"pause"}
    return basic.get(action, f"{action.replace('set_', '').replace('_', ' ')} {value}")
def device(name: str) -> str: return {"air_conditioner":"AC", "smart_plug":"smart plug", "door_lock":"door lock"}.get(name, name.replace("_", " "))


def render(case: tuple[str,str,str,object,str]) -> list[tuple[str,str]]:
    dev, loc, action, value, validity = case; d, l, a = device(dev), loc.replace("_", " "), act(action, value) if action else ""
    if validity == "ambiguous":
        return [("direct",f"nayi request mein {d} {a} karna"),("compact",f"location bataye baghair {d.replace(' ','')} {a.replace(' ','')}"),("polite",f"please kisi jagah ka {d} {a} kar dein"),("question",f"kya {d} ko {a} kiya ja sakta hai"),("spoken",f"sunain bas {d} {a} chahiye")]
    if validity == "malformed":
        return [("direct",f"nayi request {d} idhar udhar alfaaz"),("compact",f"{d.replace(' ','')} kya phir ulta seedha"),("polite",f"please {d} be rabt jumla tamam"),("question",f"kya {d} phir aur magar random"),("spoken",f"sunain {d} lafz tootay huay bas")]
    return [("direct",f"nayi request mein {l} ka {d} {a} karna"),("compact",f"abhi {l.replace(' ','')} {d.replace(' ','')} {a.replace(' ','')} apply"),("polite",f"meherbani se {l} wale {d} par {a} laga dein"),("question",f"kya {l} ke {d} ko {a} kiya ja sakta hai"),("spoken",f"sunain {l} mein maujood {d} seedha {a} chahiye")]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cases = {
        "valid": [("light","living_room","set_brightness",80,"valid"),("fan","bedroom","set_speed",3,"valid"),("air_conditioner","dining_room","set_mode","cool","valid"),("television","bedroom","set_channel",10,"valid"),("speaker","kitchen","set_volume",40,"valid"),("curtain","study","set_position",75,"valid"),("heater","garage","set_temperature",30,"valid"),("camera","patio","start_recording","","valid"),("door_lock","back_entrance","lock","","valid"),("smart_plug","garage","turn_on","","valid")],
        "invalid_parameter": [("light","kitchen","set_brightness",321,"invalid_parameter"),("fan","patio","set_speed",17,"invalid_parameter"),("curtain","dining_room","set_position",121,"invalid_parameter"),("air_conditioner","study","set_temperature",47,"invalid_parameter"),("air_conditioner","bedroom","set_mode","ultra","invalid_parameter"),("heater","study","set_temperature",41,"invalid_parameter"),("television","living_room","set_volume",111,"invalid_parameter"),("television","dining_room","set_channel",909,"invalid_parameter"),("speaker","patio","set_volume",222,"invalid_parameter"),("thermostat","study","set_temperature",3,"invalid_parameter")],
        "unsupported_action": [("light","garage","play","","unsupported_action"),("fan","study","lock","","unsupported_action"),("smart_plug","kitchen","open","","unsupported_action"),("curtain","patio","set_volume",65,"unsupported_action"),("air_conditioner","living_room","set_channel",65,"unsupported_action"),("heater","bedroom","start_recording","","unsupported_action"),("television","dining_room","set_speed",65,"unsupported_action"),("door_lock","garage","turn_on","","unsupported_action"),("camera","main_entrance","set_temperature",65,"unsupported_action"),("speaker","study","unlock","","unsupported_action")],
        "unavailable_device": [("fan","hallway","turn_on","","unavailable_device"),("smart_plug","dining_room","turn_off","","unavailable_device"),("curtain","garage","open","","unavailable_device"),("air_conditioner","kitchen","turn_on","","unavailable_device"),("heater","patio","turn_on","","unavailable_device"),("television","study","turn_off","","unavailable_device"),("door_lock","living_room","lock","","unavailable_device"),("camera","bedroom","turn_on","","unavailable_device"),("thermostat","kitchen","set_temperature",22,"unavailable_device"),("speaker","garage","play","","unavailable_device")],
        "ambiguous": [("light","","turn_on","","ambiguous"),("fan","","set_speed",3,"ambiguous"),("smart_plug","","turn_off","","ambiguous"),("curtain","","open","","ambiguous"),("air_conditioner","","set_mode","cool","ambiguous"),("heater","","set_temperature",24,"ambiguous"),("television","","set_channel",10,"ambiguous"),("door_lock","","unlock","","ambiguous"),("camera","","start_recording","","ambiguous"),("speaker","","set_volume",40,"ambiguous")],
        "malformed": [(name,"","","","malformed") for name in ["light","fan","smart_plug","curtain","air_conditioner","heater","television","door_lock","camera","speaker"]],
    }
    rows=[]; group_index=0
    for validity in ("valid","ambiguous","unavailable_device","unsupported_action","invalid_parameter","malformed"):
        for case in cases[validity]:
            group_index += 1
            for variation_index,(variation,text) in enumerate(render(case),1):
                dev,loc,action,value,_=case
                rows.append({"challenge_id":f"fsr_v1_cmd_{group_index:03d}_{variation_index}","semantic_group_id":f"fsr_v1_sg_{group_index:03d}","variation_type":variation,"command_text":text,"device_type":dev,"location":loc,"action":action,"parameter_value":value,"validity":validity})
    with DATA.open("w",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    prior=set()
    for source in [TRAIN,*PRIOR]:
        with source.open(encoding="utf-8",newline="") as handle: prior.update(row["command_text"].strip().casefold() for row in csv.DictReader(handle))
    overlap=sum(row["command_text"].strip().casefold() in prior for row in rows)
    if overlap or len(rows)!=300 or group_index!=60: raise PermissionError(f"Freeze audit failed: overlap={overlap}, rows={len(rows)}, groups={group_index}")
    protocol={"challenge_id":"full-spectrum-regression-v1","status":"frozen_pre_inference","frozen_date":"2026-11-27","commands":300,"semantic_groups":60,"categories":{label:50 for label in cases},"variations_per_group":5,"v1_candidate_sha256":digest(V1),"v2_candidate_sha256":digest(V2),"dataset_sha256":digest(DATA),"exact_text_overlap_with_training_or_prior_challenges":overlap,"predeclared_primary_metrics":["v2 full-operation exact rate","v2 valid-command false-rejection rate","v2 invalid-command unsafe-execution rate","v2-minus-v1 full-operation exact rate"],"resampling_unit":"semantic_group_id","post_freeze_changes_prohibited":True,"claim_guardrail":"Balanced researcher-authored synthetic regression challenge; not natural-user evidence."}
    protocol_path=OUT/"protocol.json";protocol_path.write_text(json.dumps(protocol,indent=2)+"\n",encoding="utf-8")
    manifest={"commands_sha256":digest(DATA),"protocol_sha256":digest(protocol_path),"builder_sha256":digest(Path(__file__)),"v1_candidate_sha256":digest(V1),"v2_candidate_sha256":digest(V2)}
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(protocol,indent=2))


if __name__=="__main__":main()
