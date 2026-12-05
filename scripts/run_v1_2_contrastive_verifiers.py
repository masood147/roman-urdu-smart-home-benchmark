"""Run both verifiers with paired training-only location demonstrations, then consensus."""
import json
from pathlib import Path

import run_v1_2_np_cross_verifier as verifier
import run_v1_2_verifier_consensus as consensus
from run_v1_1_policy_gate import digest

ROOT = Path(__file__).resolve().parents[1]
ORDERED_IDS = (
    "v1_2_div_0001", "v1_2_div_0054",  # living room vs bedroom
    "v1_2_div_0058", "v1_2_div_0129",  # kitchen vs dining room
    "v1_2_div_0008", "v1_2_div_0041",  # front vs back entrance
    "v1_2_div_0267", "v1_2_div_0074",  # hallway vs garage
    "v1_2_div_0236", "v1_2_div_0300",  # study vs patio
    "v1_2_div_0071", "v1_2_div_0073",  # additional action/value contrasts
)
INSTRUCTION = (
    " The demonstrations are ordered as contrastive location pairs. Preserve each distinction; "
    "do not collapse locations merely because their descriptions share words such as room, food, "
    "door, or place. Infer by the complete evidence phrase."
)
MODELS = (
    ("llama3.2-3b", Path.home() / "AppData/Local/RomanUrduHomeBench/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
     ROOT / "results/phase2/semantic_contrastive_verifier_llama3b_v1_2"),
    ("qwen2.5-3b", ROOT / "models/llm/qwen2.5-3b-instruct-q4_k_m.gguf",
     ROOT / "results/phase2/semantic_contrastive_verifier_qwen3b_v1_2"),
)
CONSENSUS_OUTPUT = ROOT / "results/phase2/semantic_contrastive_consensus_v1_2"


def ordered_demos(train):
    rows = {row["command_id"]: row for row in train}
    return [rows[command_id] for command_id in ORDERED_IDS]


def annotate(output, name, weights):
    path = output / "summary.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    value["verifier_model"] = name
    value["contrastive_instruction"] = INSTRUCTION.strip()
    value["verifier_weights_sha256"] = digest(weights)
    value["orchestrator_sha256"] = digest(Path(__file__))
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main():
    verifier.PROMPT = verifier.PROMPT + INSTRUCTION
    verifier.select_demos = ordered_demos
    for name, weights, output in MODELS:
        verifier.WEIGHTS = weights
        verifier.OUTPUT = output
        verifier.main()
        annotate(output, name, weights)
    consensus.LLAMA = MODELS[0][2]
    consensus.QWEN = MODELS[1][2]
    consensus.OUTPUT = CONSENSUS_OUTPUT
    consensus.main()
    path = CONSENSUS_OUTPUT / "summary.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    value["contrastive_instruction"] = INSTRUCTION.strip()
    value["orchestrator_sha256"] = digest(Path(__file__))
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
