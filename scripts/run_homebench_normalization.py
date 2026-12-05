"""Compare raw and conservatively normalized wording on the development set."""

import csv
import json
import re
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import urlopen

from run_homebench_development import (
    DATA, DEMO_IDS, INFERENCE, MODELS, RESULTS, ROOT, SERVER, call_constrained, digest,
    evaluate_command, load_policy, response_format, summarize, system_prompt,
)
from src.normalizer import RomanUrduNormalizer

MODEL = "qwen3b"
BASELINE = RESULTS.with_name("development_json_constrained_v1") / MODEL
OUTPUT = RESULTS.with_name("development_normalization_v1") / MODEL
NUMBERS = {
    "ek sau chalees": 140, "do sau": 200, "ek sau": 100,
    "aik": 1, "ek": 1, "teen": 3, "chaar": 4, "paanch": 5, "das": 10,
    "barah": 12, "athara": 18, "bees": 20, "baees": 22, "chaubees": 24,
    "pachis": 25, "tees": 30, "chalees": 40, "paintalees": 45,
    "pachaas": 50, "sattar": 70, "pachattar": 75, "assi": 80,
}
NUMBER_PATTERN = re.compile(
    r"\b(" + "|".join(map(re.escape, sorted(NUMBERS, key=len, reverse=True)))
    + r")\b(?=\s+(?:feesad|percent|degree|number|pe|par|tak)\b)", re.IGNORECASE
)


def normalize(text):
    result = RomanUrduNormalizer().normalize(text)
    changes = result["transformations"]

    def convert(match):
        source = match.group(0)
        target = str(NUMBERS[source.casefold()])
        changes.append({"rule_id": "roman_number_in_parameter_context", "category": "numeric_word",
                        "source": source, "target": target})
        return target

    return NUMBER_PATTERN.sub(convert, result["normalized_text"]), changes


def main():
    policy = load_policy()
    weights = ROOT / "models/llm" / MODELS[MODEL]
    baseline_path = BASELINE / "four_shot.jsonl"
    reference = json.loads((BASELINE / "summary.json").read_text(encoding="utf-8"))
    prompt = system_prompt(policy)
    checks = {"weights_sha256": digest(weights), "data_sha256": digest(DATA), "system_prompt": prompt,
              "demonstration_ids": DEMO_IDS, "inference": INFERENCE, "response_format": response_format()}
    if any(reference[key] != value for key, value in checks.items()):
        raise ValueError("Baseline inputs changed")
    baseline = [json.loads(line) for line in baseline_path.read_text(encoding="utf-8").splitlines()]
    with DATA.open(encoding="utf-8", newline="") as handle:
        rows = {row["command_id"]: row for row in csv.DictReader(handle)}
    prefix = [{"role": "system", "content": prompt}]
    for demo in (rows[key] for key in DEMO_IDS):
        prefix.extend(({"role": "user", "content": demo["command_text"]},
                       {"role": "assistant", "content": '{"operations":' + demo["gold_operations"] + "}"}))
    OUTPUT.mkdir(parents=True)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    endpoint = f"http://127.0.0.1:{port}"
    outputs = []
    with (OUTPUT / "server.log").open("wb") as log:
        server = subprocess.Popen(
            [str(SERVER), "-m", str(weights), "--host", "127.0.0.1", "--port", str(port),
             "-c", "8192", "-np", "1", "-t", "6", "--no-ui"],
            stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        try:
            for _ in range(120):
                if server.poll() is not None:
                    raise RuntimeError("Model exited; see server.log")
                try:
                    with urlopen(endpoint + "/health", timeout=2):
                        break
                except URLError:
                    time.sleep(0.5)
            else:
                raise RuntimeError("Model did not become ready")
            path = OUTPUT / "predictions.jsonl"
            with path.open("x", encoding="utf-8") as handle:
                for original in baseline:
                    row = rows[original["command_id"]]
                    text, changes = normalize(row["command_text"])
                    record = dict(original, normalized_text=text, transformations=changes, reused=not changes)
                    if changes:
                        raw, latency, finish = call_constrained(endpoint, MODEL, prefix + [{"role": "user", "content": text}])
                        scores = evaluate_command(raw, json.loads(row["gold_operations"]), policy)
                        scores.pop("final_state")
                        record.update(raw_response=raw, latency_ms=latency, finish_reason=finish, scores=scores)
                    outputs.append(record)
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    handle.flush()
        finally:
            server.terminate()
            server.wait(timeout=15)
    changed = [row for row in outputs if row["transformations"]]
    raw_changed = [row for row, normalized in zip(baseline, outputs, strict=True) if normalized["transformations"]]
    report = {"scope": "development_only", "raw": summarize(baseline), "normalized": summarize(outputs),
              "changed_commands": len(changed), "raw_changed_subset": summarize(raw_changed),
              "normalized_changed_subset": summarize(changed), "number_rules": NUMBERS,
              "baseline_sha256": digest(baseline_path), "predictions_sha256": digest(path), **checks}
    (OUTPUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("raw", "normalized", "changed_commands")}, indent=2))


if __name__ == "__main__":
    main()
