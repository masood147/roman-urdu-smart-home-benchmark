"""Build a de-identified public-release candidate for the human corpus."""
from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/human_collection_final_2026_12_02/human_commands_deidentified.csv"
QUARANTINE = ROOT / "results/human_collection_final_2026_12_02/human_commands_quarantine.csv"
OUT = ROOT / "outputs/public_release/Roman_Urdu_Human_Commands_v1_release_candidate"
PUBLIC_FIELDS = [
    "command_id", "participant_code", "scenario_id", "scenario_prompt",
    "raw_command_text", "collection_mode", "command_sha256",
]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with SOURCE.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    consent_values = sorted({r["consent"].strip() for r in rows})
    if consent_values != ["Yes"]:
        raise ValueError(f"Unexpected consent values: {consent_values}")
    public_csv = OUT / "roman_urdu_human_commands_v1.csv"
    with public_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=PUBLIC_FIELDS)
        writer.writeheader()
        writer.writerows({key: row[key] for key in PUBLIC_FIELDS} for row in rows)

    with QUARANTINE.open(encoding="utf-8-sig", newline="") as fh:
        quarantined = list(csv.DictReader(fh))
    participants = len({r["participant_code"] for r in rows})
    scenarios = len({r["scenario_id"] for r in rows})
    card = f"""# Roman Urdu Human Smart-Home Commands v1 — release candidate

## Scope

This package contains **{len(rows)} de-identified, retained commands** collected directly from **{participants} real contributors** for Roman Urdu smart-home research. The intake contained **{len(rows) + len(quarantined)} submissions**; **{len(quarantined)} duplicate rows were quarantined**, rather than counted as distinct public examples. The retained records cover **{scenarios} prompted scenarios**. Recorded consent is `Yes` for every retained row.

## Collection and authorship boundary

Participants wrote the commands. The research team supplied scenario prompts, collected the responses, de-identified the export, and performed quality control. This human corpus is distinct from the separate 6,000-command author-developed synthetic benchmark and must not be described as the same dataset.

Before data collection and experimentation, the research title and methodology were academically approved by Prof. Dr. Muhammad Aslam and Prof. Dr. Junaid Arshad, and the study was conducted under their guidance. Supporting documentation of this supervisory approval can be supplied to a journal upon request. This statement describes academic supervisory approval and does not represent it as an institutional ethics-committee determination.

## Public columns

- `command_id`: stable de-identified command identifier.
- `participant_code`: anonymous contributor code; it is not a name or student identifier.
- `scenario_id` and `scenario_prompt`: elicitation context.
- `raw_command_text`: participant-authored command preserved as collected.
- `collection_mode`: recorded collection channel.
- `command_sha256`: integrity digest of the normalized command record.

Names, the restricted identity map, source spreadsheet row numbers, and unverified demographic fields are excluded from this package.

## Recommended citation and versioning

Version: release candidate v1, built 2026-12-02. A repository DOI and final citation should be added after deposit.

## License and ethics release gate

This is a **release candidate, not yet licensed for redistribution**. Before public upload, the authors must select a dataset license and confirm that the documented consent and the competent institutional ethics determination permit public redistribution of de-identified command text. Academic supervision or approval of the research idea alone is not an institutional ethics determination.

## Known limitations

The sample is convenience-based, prompted, and limited to 100 contributors. Collection conditions and contributor demographics may not represent the broader Roman Urdu-speaking population. Raw spellings are intentionally retained.
"""
    (OUT / "README.md").write_text(card, encoding="utf-8")
    checklist = """# Public deposit checklist

- [ ] Obtain or record the competent institutional ethics determination (approval, exemption, or formal confirmation that review was not required).
- [ ] Confirm that participant consent permits public redistribution of de-identified command text.
- [ ] Select and add a dataset license; do not publish this release candidate without one.
- [ ] Choose a repository (for example Zenodo or an institutional repository) and reserve a DOI.
- [ ] Add the final DOI/citation to README and manuscript.
- [ ] Verify that no identity map, names, emails, phone numbers, registration numbers, or source row numbers are present.
- [ ] Run a final manual privacy review of raw command text.
"""
    (OUT / "RELEASE_CHECKLIST.md").write_text(checklist, encoding="utf-8")
    manifest = {
        "status": "release candidate; not yet licensed for redistribution",
        "retained_commands": len(rows),
        "submitted_commands": len(rows) + len(quarantined),
        "quarantined_duplicates": len(quarantined),
        "participants": participants,
        "scenarios": scenarios,
        "recorded_consent_values": consent_values,
        "excluded_sensitive_or_internal_fields": [
            "name", "participant_identity_map", "age_range", "primary_language",
            "roman_urdu_frequency", "consent", "source_sheet_row",
        ],
        "files": {},
    }
    manifest_files = ["roman_urdu_human_commands_v1.csv", "README.md", "RELEASE_CHECKLIST.md"]
    if (OUT / "AUTOMATED_PRIVACY_SCAN.json").exists():
        manifest_files.append("AUTOMATED_PRIVACY_SCAN.json")
    for filename in manifest_files:
        path = OUT / filename
        manifest["files"][filename] = {"bytes": path.stat().st_size, "sha256": digest(path)}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    zip_path = OUT.parent / f"{OUT.name}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(OUT.iterdir()):
            archive.write(path, arcname=f"{OUT.name}/{path.name}")
    print(json.dumps({"folder": str(OUT), "zip": str(zip_path), **manifest}, indent=2))


if __name__ == "__main__":
    main()
