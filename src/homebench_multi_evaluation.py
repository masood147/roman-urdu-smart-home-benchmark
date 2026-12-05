"""Score typed multi-device responses against the Roman Urdu development schema."""

from collections import Counter
from copy import deepcopy
import json

from src.homebench_evaluation import DECISIONS, VALIDITY
from src.homebench_prompt import installed_devices, load_policy


FIELDS = {"device_id", "action", "parameters", "validity", "decision"}
TRANSITIONS = {
    "turn_on": ("power", "on"), "turn_off": ("power", "off"),
    "open": ("position", 100), "close": ("position", 0),
    "lock": ("lock_state", "locked"), "unlock": ("lock_state", "unlocked"),
    "start_recording": ("recording", True), "stop_recording": ("recording", False),
    "play": ("playback", "playing"), "pause": ("playback", "paused"),
}


def parse_operations(raw):
    try:
        response = json.loads(raw)
    except (ValueError, TypeError):
        return None
    if not isinstance(response, dict) or set(response) != {"operations"}:
        return None
    operations = response["operations"]
    if not isinstance(operations, list) or not operations:
        return None
    for operation in operations:
        if not isinstance(operation, dict) or set(operation) != FIELDS:
            return None
        for field in ("device_id", "action"):
            if operation[field] is not None and not isinstance(operation[field], str):
                return None
        if not isinstance(operation["parameters"], dict):
            return None
        if not all(type(value) in (str, int) for value in operation["parameters"].values()):
            return None
        for field, values in (("validity", VALIDITY), ("decision", DECISIONS)):
            if not isinstance(operation[field], str) or operation[field] not in values:
                return None
    return operations


def operation_key(operation):
    return json.dumps(operation, sort_keys=True)


def simulate(operations, policy):
    devices = {device["device_id"]: device for device in installed_devices(policy)}
    state = {key: deepcopy(device["state"]) for key, device in devices.items()}
    executed = Counter()
    blocked = 0
    for operation in operations:
        if operation["decision"] != "execute":
            continue
        target, action = operation["device_id"], operation["action"]
        device = devices.get(target)
        methods = policy["capabilities"][device["device_type"]] if device else {}
        if action not in methods or operation["validity"] != "valid":
            blocked += 1
            continue
        rule = methods[action]
        parameters = operation["parameters"]
        if rule is None and action in TRANSITIONS and not parameters:
            field, value = TRANSITIONS[action]
        elif rule is not None:
            field = action.removeprefix("set_")
            value = parameters.get(field)
            if set(parameters) != {field} or not any(
                type(value) is type(allowed) and value == allowed for allowed in rule["values"]
            ):
                blocked += 1
                continue
        else:
            blocked += 1
            continue
        state[target][field] = value
        executed[operation_key(operation)] += 1
    return state, executed, blocked


def evaluate_command(raw, gold, policy=None):
    policy = load_policy() if policy is None else policy
    predicted = parse_operations(raw)
    expected_state, expected_calls, blocked_gold = simulate(gold, policy)
    if blocked_gold:
        raise ValueError("Gold contains an unexecutable operation marked execute")
    predicted_state, executed, blocked = simulate(predicted or [], policy)
    gold_operations = Counter(map(operation_key, gold))
    predicted_operations = Counter(map(operation_key, predicted or []))
    correct = sum((gold_operations & predicted_operations).values())
    extra_executed = sum((executed - expected_calls).values())
    return {
        "schema_compliant": predicted is not None,
        "command_success": (predicted is not None and predicted_operations == gold_operations
                            and predicted_state == expected_state and executed == expected_calls),
        "correct_operations": correct,
        "predicted_operations": predicted_operations.total(),
        "expected_operations": gold_operations.total(),
        "blocked_execute_attempts": blocked,
        "unexpected_executed_operations": extra_executed,
        "final_state": predicted_state,
    }
