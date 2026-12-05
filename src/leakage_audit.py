"""Static split-leakage checks for dataset construction plans.

This module never invokes the research processing pipeline. Template folding is
used only to detect overlap; it is not a normalization rule source.
"""

from __future__ import annotations

from collections import defaultdict
import re
from typing import Any, Iterable


SPACE = re.compile(r"\s+")
NUMBER = re.compile(
    r"(?<![a-z])(?:-?\d+|zero|one|two|three|four|five|twenty|fifty|seventy|ninety|hundred)(?![a-z])"
)


def fold_surface_template(text: str) -> str:
    """Fold controlled slots for overlap detection, not command inference."""
    folded = text.casefold()
    replacements = (
        (r"\b(?:living\s*room|bed\s*room|bedroom|kitchen|drawing\s*room)\b", "<location>"),
        (r"\b(?:light|lite|fan|pankha|plug|smart\s+plug|curtain|parda|ac|air\s+conditioner|heater)\b", "<device>"),
        (r"\b(?:krdo|kardo)\b", "kar do"),
        (r"\bkro\b", "karo"),
        (r"\bbnd\b", "band"),
    )
    for pattern, target in replacements:
        folded = re.sub(pattern, target, folded)
    folded = NUMBER.sub("<value>", folded)
    folded = re.sub(r"[^a-z<>\s]", " ", folded)
    return SPACE.sub(" ", folded).strip()


def audit_records(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(records)
    findings: list[dict[str, Any]] = []

    def cross_split_findings(key_name: str, severity: str, finding_type: str) -> None:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            key = str(row.get(key_name, "")).strip().casefold()
            if key:
                groups[key].append(row)
        for key, matches in groups.items():
            splits = sorted({str(row.get("split")) for row in matches})
            if len(splits) > 1:
                findings.append(
                    {
                        "severity": severity,
                        "type": finding_type,
                        "key": key,
                        "splits": splits,
                        "groups": sorted({str(row.get("variation_group_id")) for row in matches}),
                        "row_count": len(matches),
                    }
                )

    cross_split_findings("variation_group_id", "critical", "variation_group_crosses_splits")
    cross_split_findings("command_text", "critical", "exact_command_crosses_splits")
    cross_split_findings("lineage_key", "high", "source_lineage_crosses_splits")

    template_rows = []
    for row in rows:
        template_rows.append({**row, "surface_template": fold_surface_template(str(row.get("command_text", "")))})
    rows = template_rows
    cross_split_findings("surface_template", "warning", "surface_template_crosses_splits")

    semantic: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = tuple(
            str(row.get(field, "")).casefold()
            for field in ("device", "action", "parameter_name", "validity")
        )
        semantic[key].append(row)
    for key, matches in semantic.items():
        splits = sorted({str(row.get("split")) for row in matches})
        groups = {str(row.get("variation_group_id")) for row in matches}
        if len(splits) > 1 and len(groups) > 1:
            findings.append(
                {
                    "severity": "informational",
                    "type": "semantic_class_crosses_splits",
                    "key": "|".join(key),
                    "splits": splits,
                    "groups": sorted(groups),
                    "row_count": len(matches),
                }
            )

    severity_counts = {
        severity: sum(item["severity"] == severity for item in findings)
        for severity in ("critical", "high", "warning", "informational")
    }
    return {
        "row_count": len(rows),
        "group_count": len({row.get("variation_group_id") for row in rows}),
        "split_counts": {
            split: sum(row.get("split") == split for row in rows)
            for split in ("train", "validation", "test")
        },
        "severity_counts": severity_counts,
        "passes_hard_leakage_gate": severity_counts["critical"] == 0 and severity_counts["high"] == 0,
        "findings": sorted(
            findings,
            key=lambda item: (item["severity"], item["type"], item["key"]),
        ),
    }

