"""Apply a deterministic virtual-home safety gate to fixed v1.1 NB predictions."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v1_1/frozen/synthetic_v1_1_freeze_1/development_commands.csv"
PREDICTIONS = ROOT / "results/phase2/nb_development_v1_1/validation_predictions.csv"
POLICY = ROOT / "config/virtual_home_v1_0_candidate.json"
BASELINE = ROOT / "results/phase2/nb_development_v1_1/metrics.json"
OUTPUT = ROOT / "results/phase2/nb_policy_gate_v1_1"

DEVICE_ALIASES = {"smart_plug": ("smart plug", "plug"), "air_conditioner": ("air conditioner", "ac"),
    "door_lock": ("door lock", "darwazay ka lock"), "television": ("television", "tv"),
    "light": ("light", "batti"), "fan": ("fan", "pankha"), "curtain": ("curtain", "parda"),
    "heater": ("heater",), "camera": ("camera",), "thermostat": ("thermostat", "temperature control"),
    "speaker": ("speaker",)}
LOCATION_ALIASES = {"living_room": ("living room", "livingroom", "drawing room"),
    "bedroom": ("bedroom", "kamra"), "kitchen": ("kitchen", "rasoi"),
    "dining_room": ("dining room", "diningroom", "khany wala kamra"),
    "study": ("study room", "study"), "hallway": ("hallway", "raasta"),
    "garage": ("garage",), "patio": ("patio", "sehan"),
    "main_entrance": ("main entrance", "mainentrance", "samnay ka darwaza"),
    "back_entrance": ("back entrance", "backentrance", "peechay ka darwaza")}
ACTION_CUES = {"turn_on": (" on ", "power on", "chala do"), "turn_off": (" off ", "power band", "band kar"),
    "open": (" open ", "khol do"), "close": (" close ", "lapait do"), "lock": (" lock ", "taala laga"),
    "unlock": (" unlock ", "taala khol"), "start_recording": ("recording start", "record karna shuru"),
    "stop_recording": ("recording stop", "record karna band"), "play": (" play ", "chala do"),
    "pause": (" pause ", "rok do"), "set_brightness": ("brightness", "roshni"),
    "set_speed": ("speed", "raftaar"), "set_temperature": ("temperature", "darja hararat"),
    "set_position": ("position", "jaga"), "set_volume": ("volume", "awaz"),
    "set_channel": ("channel",), "set_mode": ("mode",)}


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def contains(text, phrase):
    return re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", text) is not None


def longest_alias(text, mapping):
    found = [(len(alias), key) for key, aliases in mapping.items() for alias in aliases if contains(text, alias)]
    return max(found)[1] if found else ""


def action_present(text, action):
    padded = f" {text} "
    return bool(action and any(cue in padded for cue in ACTION_CUES.get(action, ())))


def gate(text, predicted_action, predicted_validity, policy):
    folded = " ".join(re.findall(r"[a-z0-9]+", text.casefold()))
    if predicted_validity == "malformed":
        return predicted_validity, "retain_malformed"
    device = longest_alias(folded, DEVICE_ALIASES)
    location = longest_alias(folded, LOCATION_ALIASES)
    if not device or not predicted_action or not action_present(folded, predicted_action):
        return "ambiguous", "missing_device_or_action_evidence"
    if not location:
        return "ambiguous", "missing_location_evidence"
    if location not in policy["device_locations"].get(device, []):
        return "unavailable_device", "inventory_block"
    if predicted_action not in policy["capabilities"].get(device, {}):
        return "unsupported_action", "capability_block"
    spec = policy["capabilities"][device][predicted_action]
    if spec is not None:
        numbers = [int(x) for x in re.findall(r"(?<![a-z0-9])-?\d+(?![a-z0-9])", folded)]
        invalid_values = {str(v).casefold() for v in policy.get("invalid_parameter_values", {}).get(predicted_action, [])}
        words = set(folded.split())
        if (numbers and numbers[-1] not in spec["values"]) or invalid_values & words:
            return "invalid_parameter", "parameter_block"
    return "valid", "policy_allow"


def metric(gold, pred):
    labels = sorted(set(gold) | set(pred)); f1s = []
    for label in labels:
        tp=sum(g==label and p==label for g,p in zip(gold,pred)); fp=sum(g!=label and p==label for g,p in zip(gold,pred)); fn=sum(g==label and p!=label for g,p in zip(gold,pred))
        pr=tp/(tp+fp) if tp+fp else 0; rc=tp/(tp+fn) if tp+fn else 0; f1s.append(2*pr*rc/(pr+rc) if pr+rc else 0)
    return {"accuracy": sum(g==p for g,p in zip(gold,pred))/len(gold), "macro_f1": sum(f1s)/len(f1s)}


def main():
    baseline=json.loads(BASELINE.read_text(encoding="utf-8")); policy=json.loads(POLICY.read_text(encoding="utf-8"))
    with DATA.open(encoding="utf-8",newline="") as h: validation={r["command_id"]:r for r in csv.DictReader(h) if r["split"]=="validation"}
    with PREDICTIONS.open(encoding="utf-8",newline="") as h: fixed=list(csv.DictReader(h))
    if len(fixed)!=825 or set(validation)!={r["command_id"] for r in fixed}: raise ValueError("Prediction/data mismatch")
    rows=[]
    for pred in fixed:
        source=validation[pred["command_id"]]; gated,reason=gate(source["command_text"],pred["word_1_2gram_action"],pred["word_1_2gram_validity"],policy)
        rows.append({"command_id":pred["command_id"],"gold_validity":source["validity"],"baseline_validity":pred["word_1_2gram_validity"],"gated_validity":gated,"gate_reason":reason})
    OUTPUT.mkdir(parents=True,exist_ok=True); out=OUTPUT/"validation_predictions.csv"
    with out.open("w",encoding="utf-8",newline="") as h: w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    gold=[r["gold_validity"] for r in rows]; before=[r["baseline_validity"] for r in rows]; after=[r["gated_validity"] for r in rows]
    summary={"scope":"development_validation_only_post_hoc_fixed_predictions","commands":825,"test_read":False,
        "baseline":metric(gold,before),"policy_gate":metric(gold,after),
        "changed_predictions":sum(a!=b for a,b in zip(before,after)),"corrected":sum(a!=g and b==g for g,a,b in zip(gold,before,after)),
        "harmed":sum(a==g and b!=g for g,a,b in zip(gold,before,after)),"source_predictions_sha256":digest(PREDICTIONS),
        "runner_sha256":digest(Path(__file__)),"output_sha256":digest(out)}
    (OUTPUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8");print(json.dumps(summary,indent=2))


if __name__=="__main__": main()
