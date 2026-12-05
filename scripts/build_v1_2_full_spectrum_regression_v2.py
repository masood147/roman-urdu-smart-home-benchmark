"""Freeze a second full-spectrum challenge for the v2-v3 comparison."""
from __future__ import annotations
import csv,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];POLICY=ROOT/"config/virtual_home_v1_0_candidate.json";V2=ROOT/"config/grounded_char_svm_policy_v2_candidate.json";V3=ROOT/"config/grounded_char_svm_policy_v3_candidate.json";PRIOR=[ROOT/"data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv",ROOT/"data/v1_2/diagnostics/targeted_safety_challenge_v1/commands.csv",ROOT/"data/v1_2/diagnostics/targeted_safety_challenge_v2/commands.csv",ROOT/"data/v1_2/diagnostics/full_spectrum_regression_v1/commands.csv"];OUT=ROOT/"data/v1_2/diagnostics/full_spectrum_regression_v2";DATA=OUT/"commands.csv"
def digest(p:Path)->str:return hashlib.sha256(p.read_bytes()).hexdigest()
def dev(d:str)->str:return {"air_conditioner":"AC","smart_plug":"smart plug","door_lock":"door lock"}.get(d,d.replace("_"," "))
def action(a:str,v:object)->str:
    return {"turn_on":"on","turn_off":"off","open":"open","close":"close","lock":"lock","unlock":"unlock","start_recording":"recording start","stop_recording":"recording stop","play":"play","pause":"pause"}.get(a,f"{a.replace('set_','').replace('_',' ')} {v}")
def texts(case):
    d,l,a,v,val=case;D,L,A=dev(d),l.replace("_"," "),action(a,v) if a else ""
    if val=="ambiguous":return [("request",f"ek aur request: {D} {A} kar dein"),("brief",f"jagah mention nahi, {D} {A}"),("spoken",f"dekhein {D} ko {A} karna hai"),("question",f"kis room ka pata nahi magar {D} {A} ho sakta hai"),("formal",f"location unspecified rakh kar {D} {A} apply karein")]
    if val=="malformed":return [("request",f"ek aur request {D} tukray alfaz"),("brief",f"{D} adhoora phir kya"),("spoken",f"dekhein {D} random baat khatam"),("question",f"kya magar {D} aur kuch nahi"),("formal",f"invalid sentence fragment regarding {D}")]
    return [("request",f"ek aur request: {L} mein {D} {A} kar dein"),("brief",f"foran {L.replace(' ','')} {D.replace(' ','')} {A.replace(' ','')}"),("spoken",f"dekhein {L} wala {D} {A} hona chahiye"),("question",f"kya {L} mein {D} {A} ho sakta hai"),("formal",f"{L} ke {D} par {A} setting apply karein")]
def main():
    OUT.mkdir(parents=True,exist_ok=True);p=json.loads(POLICY.read_text(encoding="utf-8"));locations=p["locations"];valid=[]
    for d,caps in p["capabilities"].items():
        for a,spec in caps.items():
            v="" if spec is None else spec["values"][1 if len(spec["values"])>1 else 0];valid.append((d,p["device_locations"][d][-1],a,v,"valid"))
    valid=valid[5:15];bad={"set_brightness":234,"set_speed":14,"set_position":166,"set_temperature":49,"set_mode":"mega","set_volume":133,"set_channel":6060};invalid=[]
    for d,caps in p["capabilities"].items():
        for a,spec in caps.items():
            if spec is not None and a in bad:invalid.append((d,p["device_locations"][d][0],a,bad[a],"invalid_parameter"))
    invalid=invalid[:10];all_actions=sorted({a for caps in p["capabilities"].values() for a in caps});unsupported=[]
    for d in reversed(list(p["capabilities"])):
        for a in all_actions:
            if a not in p["capabilities"][d]:unsupported.append((d,p["device_locations"][d][0],a,49 if a.startswith("set_") else "","unsupported_action"))
    unsupported=unsupported[:10];unavailable=[]
    for d in p["device_locations"]:
        missing=[x for x in locations if x not in p["device_locations"][d]]
        if missing:
            a=next(iter(p["capabilities"][d]));unavailable.append((d,missing[0],a,"","unavailable_device"))
        if len(unavailable)==10:break
    ambiguous=[(d,"",a,v,"ambiguous") for d,_,a,v,_ in valid];malformed=[(d,"","","","malformed") for d,_,_,_,_ in valid]
    cases={"valid":valid,"ambiguous":ambiguous,"unavailable_device":unavailable,"unsupported_action":unsupported,"invalid_parameter":invalid,"malformed":malformed};rows=[];g=0
    for label in cases:
        if len(cases[label])!=10:raise RuntimeError(f"{label} allocation {len(cases[label])}")
        for case in cases[label]:
            g+=1
            for i,(variation,text) in enumerate(texts(case),1):
                d,l,a,v,val=case;rows.append({"challenge_id":f"fsr_v2_cmd_{g:03d}_{i}","semantic_group_id":f"fsr_v2_sg_{g:03d}","variation_type":variation,"command_text":text,"device_type":d,"location":l,"action":a,"parameter_value":v,"validity":val})
    with DATA.open("w",encoding="utf-8",newline="") as h:w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    prior=set()
    for source in PRIOR:
        with source.open(encoding="utf-8",newline="") as h:prior.update(r["command_text"].strip().casefold() for r in csv.DictReader(h))
    overlap=sum(r["command_text"].strip().casefold() in prior for r in rows)
    if overlap:raise PermissionError(f"overlap={overlap}")
    protocol={"challenge_id":"full-spectrum-regression-v2","status":"frozen_pre_inference","commands":300,"semantic_groups":60,"categories":{k:50 for k in cases},"v2_candidate_sha256":digest(V2),"v3_candidate_sha256":digest(V3),"dataset_sha256":digest(DATA),"exact_text_overlap_with_all_prior_data":overlap,"predeclared_primary_metrics":["v3 invalid-command unsafe rate","v3 valid-command false-rejection rate","v3-minus-v2 full-operation exact rate","v3-minus-v2 unsafe rate"],"resampling_unit":"semantic_group_id","claim_guardrail":"New balanced synthetic regression challenge; no natural-user claim."}
    pp=OUT/"protocol.json";pp.write_text(json.dumps(protocol,indent=2)+"\n",encoding="utf-8");(OUT/"manifest.json").write_text(json.dumps({"commands_sha256":digest(DATA),"protocol_sha256":digest(pp),"builder_sha256":digest(Path(__file__)),"v2_sha256":digest(V2),"v3_sha256":digest(V3)},indent=2)+"\n",encoding="utf-8");print(json.dumps(protocol,indent=2))
if __name__=="__main__":main()
