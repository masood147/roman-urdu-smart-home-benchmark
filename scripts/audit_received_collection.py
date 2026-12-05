"""Create an immutable intake decision for a received command workbook."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

import pandas as pd


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fold(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit("Usage: audit_received_collection.py INPUT.xlsx OUTPUT_DIR")
    source = Path(sys.argv[1]).resolve()
    output = Path(sys.argv[2]).resolve()
    raw = pd.read_excel(source, sheet_name="Command_Collection", header=None, dtype=str, keep_default_na=False)
    top_text = "\n".join(str(value) for value in raw.iloc[:6].to_numpy().ravel() if str(value).strip())
    frame = pd.read_excel(source, sheet_name="Command_Collection", header=5, dtype=str, keep_default_na=False)
    frame = frame[frame["raw_command_text"].str.strip().ne("")].copy()
    normalized = frame["raw_command_text"].map(fold)
    duplicate_counts = normalized.value_counts()
    repeated = duplicate_counts[duplicate_counts.gt(1)]
    top_duplicates = [
        {"normalized_text": text, "occurrences": int(count)}
        for text, count in repeated.head(20).items()
    ]
    top_folded = top_text.casefold()
    synthetic_banner = "synthetic" in top_folded and (
        "ai-generated" in top_folded
        or "not actual participants" in top_folded
        or "no human participants" in top_folded
    )
    consent = Counter(value.strip().casefold() for value in frame["consent"])
    participant_codes = sorted(set(value.strip() for value in frame["participant_code"] if value.strip()))
    scenario_counts = Counter(value.strip() for value in frame["scenario_id"])
    reasons = []
    if synthetic_banner:
        reasons.append("Workbook explicitly declares the responses synthetic and AI-generated.")
    if consent.get("yes", 0) != len(frame):
        reasons.append(f"Only {consent.get('yes', 0)} of {len(frame)} non-empty commands have consent=Yes.")
    if participant_codes and all(code.upper().startswith("SYN") for code in participant_codes):
        reasons.append("All participant codes use the SYN prefix rather than anonymous human-participant codes.")
    if int(normalized.duplicated().sum()) > 0:
        reasons.append(f"{int(normalized.duplicated().sum())} commands duplicate an earlier normalized command text.")
    eligible = not reasons
    decision = {
        "audit_id": "received-collection-2026-12-02",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_file": source.name,
        "source_sha256": digest(source),
        "source_bytes": source.stat().st_size,
        "nonempty_commands": len(frame),
        "distinct_participant_codes": len(participant_codes),
        "scenario_counts": dict(sorted(scenario_counts.items())),
        "consent_counts": dict(sorted(consent.items())),
        "synthetic_ai_banner_present": synthetic_banner,
        "unique_normalized_command_texts": int(normalized.nunique()),
        "normalized_duplicate_rows_after_first": int(normalized.duplicated().sum()),
        "normalized_duplicate_groups": len(repeated),
        "top_normalized_duplicates": top_duplicates,
        "eligible_for_human_external_validation": eligible,
        "decision": "REJECT_FOR_HUMAN_EXTERNAL_VALIDATION" if not eligible else "PASS_TO_ANNOTATION",
        "reasons": reasons,
        "permitted_use": "May be retained as a separately labelled synthetic diagnostic only; it cannot substantiate human-data or genuine-user claims.",
        "human_protocol_consumed": False,
        "model_inference_run": False,
    }
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "intake_decision.json"
    json_path.write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Received dataset intake decision",
        "",
        f"- Decision: **{decision['decision']}**",
        f"- Non-empty commands: {len(frame)}",
        f"- Participant codes: {len(participant_codes)}",
        f"- Consent Yes: {consent.get('yes', 0)}",
        f"- Unique normalized texts: {decision['unique_normalized_command_texts']}",
        f"- Duplicate rows after first occurrence: {decision['normalized_duplicate_rows_after_first']}",
        f"- Source SHA-256: `{decision['source_sha256']}`",
        "",
        "## Reasons",
        "",
        *[f"- {reason}" for reason in reasons],
        "",
        "## Scientific handling",
        "",
        decision["permitted_use"],
        "The prospectively locked human external-validation experiment remains unconsumed, and no model inference was run on this workbook.",
    ]
    (output / "intake_decision.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({key: decision[key] for key in (
        "decision", "nonempty_commands", "distinct_participant_codes",
        "consent_counts", "unique_normalized_command_texts",
        "normalized_duplicate_rows_after_first", "human_protocol_consumed",
        "model_inference_run")}, indent=2))
    return 0 if eligible else 2


if __name__ == "__main__":
    raise SystemExit(main())
