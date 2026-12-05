"""Run Llama/Qwen full-NP verifiers with general room-function ontology, then consensus."""
import json
from pathlib import Path

import run_v1_2_np_cross_verifier as verifier
import run_v1_2_verifier_consensus as consensus
from run_v1_1_policy_gate import digest

ROOT = Path(__file__).resolve().parents[1]
ONTOLOGY = (
    " Canonical room functions: living_room is for sitting, socializing, or receiving guests; "
    "bedroom is for sleeping; kitchen is where food is cooked or prepared; dining_room is where "
    "food is eaten; study is for reading or studying; hallway connects rooms; garage stores a "
    "vehicle; patio is an outdoor courtyard; main_entrance is the front entry; back_entrance is "
    "the rear entry. Use the described function, not a shared word such as room or food."
)
MODELS = (
    ("llama3.2-3b", Path.home() / "AppData/Local/RomanUrduHomeBench/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
     ROOT / "results/phase2/semantic_ontology_verifier_llama3b_v1_2"),
    ("qwen2.5-3b", ROOT / "models/llm/qwen2.5-3b-instruct-q4_k_m.gguf",
     ROOT / "results/phase2/semantic_ontology_verifier_qwen3b_v1_2"),
)
CONSENSUS_OUTPUT = ROOT / "results/phase2/semantic_ontology_consensus_v1_2"


def annotate(output, name, weights):
    path = output / "summary.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    value["verifier_model"] = name
    value["ontology"] = ONTOLOGY.strip()
    value["verifier_weights_sha256"] = digest(weights)
    value["orchestrator_sha256"] = digest(Path(__file__))
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main():
    verifier.PROMPT = verifier.PROMPT + ONTOLOGY
    for name, weights, output in MODELS:
        if not weights.is_file():
            raise FileNotFoundError(weights)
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
    value["ontology"] = ONTOLOGY.strip()
    value["orchestrator_sha256"] = digest(Path(__file__))
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
