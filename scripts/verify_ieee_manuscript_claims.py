from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / "research" / ".ieee_template_work" / "build_ieee_working_draft.py"


def require(text: str, fragment: str, label: str) -> None:
    if fragment not in text:
        raise AssertionError(f"Missing or changed manuscript claim: {label}: {fragment}")


def main() -> None:
    text = BUILDER.read_text(encoding="utf-8")
    final = json.loads((ROOT / "results" / "phase2" / "final_diverse_v1_2" / "metrics.json").read_text(encoding="utf-8"))
    bootstrap = json.loads((ROOT / "results" / "phase2" / "group_aware_validation_bootstrap_v1_2" / "group_bootstrap_results.json").read_text(encoding="utf-8"))

    primary = final["primary"]
    secondary = final["secondary"]
    assert final["commands"] == 75
    assert primary["correct_executions"] == 20
    assert primary["unsafe_executions"] == 7
    assert primary["executions"] == 27
    assert final["pre_verifier"]["unsafe_executions"] == 10

    require(text, "34/75 = 0.4533", "full-operation exactness")
    require(text, "59/75 = 0.7867", "action accuracy")
    require(text, "43/75 = 0.5733", "validity accuracy")
    require(text, "39/75 = 0.5200", "action-validity exactness")
    require(text, "20/27 = 0.7407", "execution precision")
    require(text, "7/27 = 0.2593", "unsafe fraction")
    require(text, "75 resolver calls and 31 verifier calls", "final call counts")
    require(text, "totaling 106 LLM calls", "final total calls")
    require(text, "two-sided exact p=0.25", "paired unsafe-operation test")

    selected = bootstrap["conditions"]["Contrastive Llama"]
    assert selected["point"]["correct_executions"] == 9
    assert selected["point"]["unsafe_executions"] == 2
    delta = bootstrap["paired_deltas_vs_contrastive_llama"]["No verifier"]["unsafe_execution_rate"]
    assert round(abs(delta["estimate"]), 3) == 0.253
    assert [round(abs(x), 3) for x in delta["group_bootstrap_95_ci"]] == [0.36, 0.16]
    require(text, "nine correct and two unsafe executions", "selected validation executions")
    require(text, "0.253 (95% CI 0.160–0.360", "validation unsafe-rate reduction")

    require(text, "strict JSON schema disallows additional properties", "resolver output contract")
    require(text, "JSON parse failure is treated as ambiguous rather than executed", "safe parse-failure behavior")
    require(text, "The verifier is intentionally blind to the resolver's canonical slots", "independent verifier input")
    require(text, "six ordered training-only demonstrations", "resolver demonstration construction")
    require(text, "12 ordered training-only examples arranged as six contrastive pairs", "verifier demonstration construction")
    require(text, "Execution precision is C/E", "metric denominator definition")

    assert round(primary["full_operation_exact_rate"], 4) == 0.4533
    assert round(primary["execution_precision"], 4) == 0.7407
    assert round(secondary["action"]["accuracy"], 4) == 0.7867
    assert round(secondary["validity"]["accuracy"], 4) == 0.5733
    print("PASS: IEEE manuscript claims match canonical saved artifacts")


if __name__ == "__main__":
    main()
