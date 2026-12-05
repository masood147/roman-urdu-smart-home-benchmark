"""Run the frozen full-NP cross-verification protocol with Qwen-3B."""
import json
from pathlib import Path

import run_v1_2_np_cross_verifier as experiment
from run_v1_1_policy_gate import digest

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models/llm/qwen2.5-3b-instruct-q4_k_m.gguf"
OUTPUT = ROOT / "results/phase2/semantic_np_cross_verifier_qwen3b_v1_2"


def main():
    if not WEIGHTS.is_file():
        raise FileNotFoundError(WEIGHTS)
    experiment.WEIGHTS = WEIGHTS
    experiment.OUTPUT = OUTPUT
    experiment.main()
    summary_path = OUTPUT / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["verifier_model"] = "qwen2.5-3b-instruct-q4_k_m"
    summary["verifier_weights_sha256"] = digest(WEIGHTS)
    summary["wrapper_runner_sha256"] = digest(Path(__file__))
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
