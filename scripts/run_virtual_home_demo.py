"""Interactive Roman Urdu virtual-home demo with persistent device state."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.command_processor import StructuredCommandInterpreter
from src.normalizer import RomanUrduNormalizer
from src.simulator import SmartHomeSimulator
from src.validator import DeviceActionValidator


DEFAULT_HOME = PROJECT_ROOT / "config" / "virtual_home.json"
DEFAULT_MODELS = PROJECT_ROOT / "results" / "phase2" / "classical_development_freeze_2"


class InteractiveVirtualHome:
    def __init__(self, config_path: Path = DEFAULT_HOME, mode: str = "hybrid", models_dir: Path = DEFAULT_MODELS):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if mode not in {"hybrid", "rules"}:
            raise ValueError("mode must be hybrid or rules")
        self.mode = mode
        self.home = SmartHomeSimulator(config)
        self.normalizer = RomanUrduNormalizer()
        self.interpreter = StructuredCommandInterpreter(config)
        self.validator = DeviceActionValidator(config)
        self.action_model = None
        self.validity_model = None
        if mode == "hybrid":
            import joblib

            action_path = models_dir / "char_tfidf_linear_svm_action.joblib"
            validity_path = models_dir / "char_tfidf_linear_svm_validity.joblib"
            if not action_path.is_file() or not validity_path.is_file():
                raise FileNotFoundError("Trained Character-SVM action/validity models are missing")
            self.action_model = joblib.load(action_path)
            self.validity_model = joblib.load(validity_path)

    def process(self, command_text: str) -> dict[str, Any]:
        normalized = self.normalizer.normalize(command_text)
        interpretation = self.interpreter.interpret(
            normalized["original_text"], normalized["normalized_text"], normalized["transformations"]
        )
        ml_action = None
        ml_validity = None
        checked_interpretation = deepcopy(interpretation)
        if self.mode == "hybrid":
            ml_action = str(self.action_model.predict([command_text])[0])
            ml_validity = str(self.validity_model.predict([command_text])[0])
            checked_interpretation["action"] = ml_action or None
            if checked_interpretation.get("interpretation_status") == "parsed":
                checked_interpretation["decision"] = "candidate"
        validation = self.validator.validate(checked_interpretation)
        final_outcome = validation["outcome"]
        final_reason = validation["reason"]
        if self.mode == "hybrid" and ml_validity != "valid":
            final_outcome = "CLARIFY" if ml_validity == "ambiguous" else "REJECT"
            final_reason = f"ml_predicted_{ml_validity}"
        result = {
            "mode": self.mode,
            "command": command_text,
            "normalized": normalized["normalized_text"],
            "device_id": interpretation.get("device_id"),
            "action": checked_interpretation.get("action"),
            "parameters": deepcopy(interpretation.get("parameters", {})),
            "ml_action": ml_action,
            "ml_validity": ml_validity,
            "safety_decision": validation["outcome"],
            "safety_reason": validation["reason"],
            "decision": final_outcome,
            "reason": final_reason,
            "execution": None,
        }
        if final_outcome == "ACCEPT" and validation["outcome"] == "ACCEPT":
            request = validation["resolved_request"]
            result["execution"] = self.home.execute(
                request["device_id"], request["action"], request.get("parameters", {})
            )
        return result


def friendly_name(value: str | None) -> str:
    return (value or "unknown").replace("_", " ").title()


def state_line(state: dict[str, Any] | None) -> str:
    if not state:
        return "no state"
    return ", ".join(f"{key.replace('_', ' ')}={value}" for key, value in state.items())


def print_result(result: dict[str, Any], verbose: bool = False) -> None:
    if verbose:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    print(f"\nCommand : {result['command']}")
    print(f"Device  : {friendly_name(result.get('device_id'))}")
    print(f"Action  : {friendly_name(result.get('action'))}")
    if result.get("mode") == "hybrid":
        print(f"ML model: action={friendly_name(result.get('ml_action'))}, validity={friendly_name(result.get('ml_validity'))}")
        print(f"Safety  : {friendly_name(result.get('safety_decision'))} ({friendly_name(result.get('safety_reason'))})")
    if result["decision"] == "ACCEPT" and result["execution"]:
        execution = result["execution"]
        print("Result  : ACCEPTED AND EXECUTED")
        print(f"Before  : {state_line(execution['state_before'])}")
        print(f"After   : {state_line(execution['state_after'])}")
        if execution["state_before"] == execution["state_after"]:
            print("Note    : Device pehle se isi state mein tha, is liye visible change nahi hua.")
    elif result["decision"] == "CLARIFY":
        print("Result  : MORE INFORMATION NEEDED")
        print(f"Reason  : {friendly_name(result['reason'])}")
    else:
        print("Result  : REJECTED - state change nahi hui")
        print(f"Reason  : {friendly_name(result['reason'])}")


def print_home_state(demo: InteractiveVirtualHome) -> None:
    print("\nCurrent virtual-home state:")
    for device_id, state in demo.home.get_state().items():
        print(f"- {friendly_name(device_id)}: {state_line(state)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=DEFAULT_HOME)
    parser.add_argument("--mode", choices=["hybrid", "rules"], default="hybrid", help="hybrid uses trained Character-SVM models plus safety validation.")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--command", action="append", help="Run one command; may be repeated. Without it, interactive mode starts.")
    parser.add_argument("--verbose", action="store_true", help="Show full technical JSON output.")
    args = parser.parse_args()
    demo = InteractiveVirtualHome(args.home, args.mode, args.models_dir)
    if args.command:
        for command in args.command:
            print_result(demo.process(command), args.verbose)
        print_home_state(demo)
        return 0

    print(f"Roman Urdu Virtual Home Demo (mode: {args.mode})")
    print("Commands: devices | state | reset | quit")
    print("Example: living room light on kar do")
    while True:
        try:
            text = input("home> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nDemo closed.")
            return 0
        if not text:
            continue
        lowered = text.casefold()
        if lowered in {"quit", "exit"}:
            print("Demo closed.")
            return 0
        if lowered == "devices":
            print("\nInstalled virtual devices:")
            for device in demo.home.list_devices():
                print(f"- {friendly_name(device['device_id'])} ({friendly_name(device['device_type'])}, {friendly_name(device['location'])})")
        elif lowered == "state":
            print_home_state(demo)
        elif lowered == "reset":
            demo.home.reset()
            print("Virtual home reset to its initial state.")
        else:
            print_result(demo.process(text), args.verbose)


if __name__ == "__main__":
    raise SystemExit(main())
