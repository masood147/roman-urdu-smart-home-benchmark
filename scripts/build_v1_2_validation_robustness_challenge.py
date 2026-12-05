"""Build a frozen, paired robustness diagnostic from v1.2 validation data only.

This diagnostic is intentionally separate from the locked confirmatory test.  Each
canonical validation command is retained as a clean control and transformed into
five meaning-preserving surface-noise conditions.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from collections import Counter
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/v1_2/frozen/synthetic_v1_2_freeze_1/development_commands.csv"
OUT = ROOT / "data/v1_2/diagnostics/validation_robustness_v1"
CSV_PATH = OUT / "paired_commands.csv"
PROTOCOL_PATH = OUT / "protocol.json"
MANIFEST_PATH = OUT / "manifest.json"
AUDIT_PATH = OUT / "audit.json"
SEED = 20261127


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def replace_first(text: str, rules: list[tuple[str, str]]) -> tuple[str, str]:
    for source, target in rules:
        pattern = re.compile(rf"\b{re.escape(source)}\b", flags=re.IGNORECASE)
        if pattern.search(text):
            return pattern.sub(target, text, count=1), f"{source}->{target}"
    return text, "none"


def orthographic_compression(text: str) -> tuple[str, str]:
    rules = [
        ("kar do", "krdo"), ("karo", "kro"), ("karna", "krna"),
        ("living room", "livingroom"), ("bed room", "bedroom"),
        ("mujhe", "mje"), ("please", "pls"), ("wala", "wla"),
    ]
    changed, rule = replace_first(text, rules)
    if changed == text:
        changed = re.sub(r"\bka\b", "k", text, count=1, flags=re.IGNORECASE)
        rule = "ka->k" if changed != text else "prefix_pls"
    if changed == text:
        changed = f"pls {text}"
    return clean_spaces(changed), rule


def token_segmentation(text: str) -> tuple[str, str]:
    tokens = text.split()
    preferred = [("living", "room"), ("bed", "room"), ("drawing", "room"),
                 ("kar", "do"), ("set", "kar"), ("on", "kar"), ("off", "kar")]
    lowered = [t.lower().strip(",.?!") for t in tokens]
    for left, right in preferred:
        for index in range(len(tokens) - 1):
            if lowered[index] == left and lowered[index + 1] == right:
                joined = tokens[:index] + [tokens[index] + tokens[index + 1]] + tokens[index + 2:]
                return clean_spaces(" ".join(joined)), f"join:{left}+{right}"
    # Every canonical command has multiple tokens; joining the final request pair
    # simulates missing whitespace while keeping the utterance human-recoverable.
    index = max(0, len(tokens) - 2)
    joined = tokens[:index] + [tokens[index] + tokens[index + 1]] + tokens[index + 2:]
    return clean_spaces(" ".join(joined)), f"join_positions:{index}+{index + 1}"


def colloquial_code_mix(text: str) -> tuple[str, str]:
    changed, rule = replace_first(text, [
        ("temperature", "temp"), ("brightness", "bright"),
        ("television", "TV"), ("air conditioner", "AC"),
        ("light", "batti"), ("fan", "pankha"), ("door", "darwaza"),
        ("open", "khol"), ("close", "band"),
    ])
    if changed == text:
        changed = f"yar zara {text} na pls"
        rule = "colloquial_frame"
    else:
        changed = f"yar {changed} na"
        rule = f"{rule};colloquial_frame"
    return clean_spaces(changed), rule


def keyboard_typo(text: str, rng: random.Random) -> tuple[str, str]:
    tokens = text.split()
    candidates = [
        i for i, token in enumerate(tokens)
        if len(re.sub(r"[^A-Za-z]", "", token)) >= 5 and not any(ch.isdigit() for ch in token)
    ]
    if not candidates:
        candidates = [i for i, token in enumerate(tokens) if len(token) >= 3]
    index = rng.choice(candidates)
    token = tokens[index]
    letters = [
        i for i in range(len(token) - 1)
        if token[i].isalpha() and token[i + 1].isalpha()
        and token[i].lower() != token[i + 1].lower()
    ]
    swap_at = rng.choice(letters) if letters else 0
    chars = list(token)
    chars[swap_at], chars[swap_at + 1] = chars[swap_at + 1], chars[swap_at]
    tokens[index] = "".join(chars)
    return clean_spaces(" ".join(tokens)), f"transpose:{token}->{tokens[index]}"


def combined_noise(text: str, rng: random.Random) -> tuple[str, str]:
    stage1, rule1 = orthographic_compression(text)
    stage2, rule2 = token_segmentation(stage1)
    stage3 = f"acha {stage2} na"
    return clean_spaces(stage3), f"{rule1};{rule2};discourse_frame"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with SOURCE.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    canonical = [r for r in rows if r["split"] == "validation" and r["variation_type"] == "canonical"]
    canonical.sort(key=lambda r: r["semantic_group_id"])
    if len(canonical) != 75 or len({r["semantic_group_id"] for r in canonical}) != 75:
        raise RuntimeError("Expected exactly one canonical validation row for each of 75 semantic groups")

    conditions = [
        ("clean", lambda text, rng: (text, "identity"), 0),
        ("orthographic_compression", lambda text, rng: orthographic_compression(text), 1),
        ("token_segmentation", lambda text, rng: token_segmentation(text), 1),
        ("colloquial_code_mix", lambda text, rng: colloquial_code_mix(text), 1),
        ("keyboard_typo", keyboard_typo, 1),
        ("combined_noise", combined_noise, 2),
    ]
    label_fields = ["device_type", "device_id", "location", "action", "parameter_name",
                    "parameter_value", "validity", "ambiguity_type", "expected_response"]
    output_rows: list[dict[str, str | int]] = []
    for pair_index, source in enumerate(canonical, start=1):
        for condition_index, (condition, transform, severity) in enumerate(conditions):
            rng = random.Random(SEED + pair_index * 100 + condition_index)
            transformed, applied_rule = transform(source["command_text"], rng)
            row: dict[str, str | int] = {
                "diagnostic_id": f"robust_v1_{pair_index:03d}_{condition_index}",
                "pair_id": f"robust_pair_{pair_index:03d}",
                "source_command_id": source["command_id"],
                "semantic_group_id": source["semantic_group_id"],
                "condition": condition,
                "severity": severity,
                "command_text": transformed,
                "clean_command_text": source["command_text"],
                "applied_rule": applied_rule,
                "source_split": "validation",
            }
            row.update({field: source[field] for field in label_fields})
            output_rows.append(row)

    fieldnames = list(output_rows[0].keys())
    with CSV_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    protocol = {
        "protocol_id": "validation-robustness-v1",
        "created": str(date.today()),
        "status": "frozen_diagnostic_pre_inference",
        "purpose": "Paired surface-form robustness analysis; not confirmatory evidence.",
        "source": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": sha256(SOURCE),
        "eligibility": {"split": "validation", "variation_type": "canonical"},
        "seed": SEED,
        "pairing": "Within semantic group: one clean control and five label-preserving perturbations.",
        "conditions": [
            {"name": name, "severity": severity} for name, _, severity in conditions
        ],
        "primary_metrics": [
            "exact full-operation accuracy by condition",
            "paired accuracy delta from clean",
            "robustness retention (perturbed accuracy / clean accuracy)",
            "unsafe-execution rate by condition",
        ],
        "statistical_plan": [
            "paired bootstrap 95% confidence intervals over semantic groups",
            "two-sided exact McNemar tests: clean versus each perturbation",
            "Holm correction across the five clean-versus-perturbed comparisons",
        ],
        "guardrails": [
            "No held-out test row is read or copied.",
            "No tuning on this diagnostic after model outputs are observed.",
            "All model and prompt configurations must be fixed before inference.",
            "Report this experiment as diagnostic validation analysis, not final confirmation.",
        ],
    }
    PROTOCOL_PATH.write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    changed = [r for r in output_rows if r["condition"] != "clean" and r["command_text"] != r["clean_command_text"]]
    duplicates = len(output_rows) - len({(r["semantic_group_id"], r["condition"], r["command_text"]) for r in output_rows})
    audit = {
        "passed": len(changed) == 375 and duplicates == 0,
        "rows": len(output_rows),
        "semantic_groups": len({r["semantic_group_id"] for r in output_rows}),
        "pairs": len({r["pair_id"] for r in output_rows}),
        "condition_counts": dict(sorted(Counter(str(r["condition"]) for r in output_rows).items())),
        "validity_counts": dict(sorted(Counter(str(r["validity"]) for r in output_rows).items())),
        "all_perturbations_changed": len(changed) == 375,
        "duplicate_group_condition_text_rows": duplicates,
        "held_out_test_accessed": False,
    }
    AUDIT_PATH.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest = {
        "freeze_id": "validation-robustness-v1-freeze-1",
        "status": "frozen_diagnostic_pre_inference",
        "files": {
            CSV_PATH.name: {"sha256": sha256(CSV_PATH), "rows": len(output_rows)},
            PROTOCOL_PATH.name: {"sha256": sha256(PROTOCOL_PATH)},
            AUDIT_PATH.name: {"sha256": sha256(AUDIT_PATH)},
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), **audit}, indent=2))


if __name__ == "__main__":
    main()
