from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from docx import Document


ROOT = Path(__file__).resolve().parents[1]
DOCX = ROOT / "outputs/manuscript/Roman_Urdu_Smart_Home_IEEE_Access_Experimental_Freeze_Manuscript.docx"
FREEZE = ROOT / "results/phase2/final_experimental_freeze_v1_2/freeze.json"
REGISTRY_AUDIT = ROOT / "results/phase2/experiment_registry_v1_2/audit.json"
FREEZE_AUDIT = ROOT / "results/phase2/final_experimental_freeze_v1_2/audit.json"
REFERENCE_AUDIT = ROOT / "research/reference_audit_v1_0.md"
PACKAGE = ROOT / "outputs/reproducibility/Roman_Urdu_Smart_Home_Reproducibility_Package.zip"
OUT = ROOT / "results/submission_readiness"


def sha256(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest


def manuscript_text() -> str:
    document = Document(DOCX)
    paragraphs = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            paragraphs.extend(cell.text for cell in row.cells)
    return "\n".join(paragraphs)


def main() -> None:
    required = [DOCX, FREEZE, REGISTRY_AUDIT, FREEZE_AUDIT, REFERENCE_AUDIT, PACKAGE]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    if missing:
        raise SystemExit("Missing required artifacts:\n" + "\n".join(missing))

    text = manuscript_text()
    registry = json.loads(REGISTRY_AUDIT.read_text(encoding="utf-8"))
    freeze_audit = json.loads(FREEZE_AUDIT.read_text(encoding="utf-8"))
    reference_text = REFERENCE_AUDIT.read_text(encoding="utf-8")

    scientific_checks = {
        "dataset_6000_commands": "6,000" in text,
        "dataset_500_groups": "500 semantic groups" in text,
        "locked_test_900_commands_75_groups": "900 locked-test commands from 75 groups" in text,
        "historical_75_subset_disclosed": "historical 75-command subset" in text,
        "experiment_count_58": "58" in text and registry.get("experiments") == 58,
        "evidence_tiers_2_11_45": all(token in text for token in (
            "2 confirmatory", "11 frozen", "45 post-hoc exploratory"
        )),
        "no_new_locked_test_inference": (
            "no new locked-test inference is authorized" in text.casefold()
            and freeze_audit.get("new_locked_test_inference_authorized") is False
        ),
        "author_developed_limited_ai_provenance": "author-developed synthetic dataset with limited AI assistance" in text,
        "no_genuine_user_claim": "no genuine end-user commands" in text.casefold(),
        "data_availability_disclosure": "DATA AND CODE AVAILABILITY" in text,
        "ai_use_disclosure": "OpenAI Codex provided limited drafting support under author direction" in text and "[28]" in text,
        "all_author_biographies": "AUTHOR BIOGRAPHIES" in text and all(name in text for name in (
            "MUHAMMAD MASOOD is a Data Science student", "HAFIZ WASIF ALI is a Data Science student", "HASSAN AHMAD BIN HYDERI is a Data Science student"
        )),
        "references_28_verified": "28/28 entries now have verified titles and publication/system sources" in reference_text,
        "registry_audit_passed": registry.get("passed") is True,
        "freeze_audit_passed": freeze_audit.get("passed") is True,
    }

    administrative_blockers = {
        "verified_affiliations": "AFFILIATIONS PENDING AUTHOR VERIFICATION" in text,
        "verified_corresponding_author": "CORRESPONDING AUTHOR PENDING" in text,
        "verified_funding_declaration": "FUNDING STATUS PENDING AUTHOR CONFIRMATION" in text,
        "verified_competing_interests": "competing-interests declaration require explicit confirmation" in text,
        "individual_credit_roles": "Individual CRediT-role assignments must be confirmed" in text,
        "repository_license_and_identifier": "must select and document a repository" in text,
    }

    template_owned_placeholders = sorted(set(re.findall(
        r"(?:xxxx|20XX|X{4,})[^\n]*", text, flags=re.IGNORECASE
    )))
    scientific_pass = all(scientific_checks.values())
    ready_for_submission = scientific_pass and not any(administrative_blockers.values())
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "manuscript": str(DOCX.relative_to(ROOT)).replace("\\", "/"),
        "manuscript_sha256": sha256(DOCX),
        "reproducibility_package_sha256": sha256(PACKAGE),
        "scientific_checks": scientific_checks,
        "scientific_pass": scientific_pass,
        "administrative_blockers": administrative_blockers,
        "administrative_blocker_count": sum(administrative_blockers.values()),
        "template_owned_placeholders": template_owned_placeholders,
        "ready_for_submission": ready_for_submission,
        "interpretation": (
            "Scientific and disclosure gates pass; verified author-supplied metadata is still required."
            if scientific_pass and not ready_for_submission
            else "All automated readiness gates pass."
            if ready_for_submission
            else "One or more scientific or disclosure checks failed."
        ),
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "submission_readiness.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# IEEE Access submission readiness audit",
        "",
        f"Generated: {report['generated_utc']}",
        "",
        f"**Scientific and disclosure gates:** {'PASS' if scientific_pass else 'FAIL'}",
        f"**Submission-ready:** {'YES' if ready_for_submission else 'NO'}",
        "",
        "## Scientific and disclosure checks",
        "",
    ]
    lines.extend(
        f"- {'PASS' if passed else 'FAIL'} — {name.replace('_', ' ')}"
        for name, passed in scientific_checks.items()
    )
    lines += ["", "## Remaining administrative blockers", ""]
    lines.extend(
        f"- {name.replace('_', ' ')}"
        for name, blocked in administrative_blockers.items() if blocked
    )
    lines += [
        "",
        "## Interpretation",
        "",
        report["interpretation"],
        "Publication-date, volume, and DOI placeholders in the IEEE template are publisher-owned and are not author metadata blockers.",
    ]
    (OUT / "submission_readiness.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "scientific_pass": scientific_pass,
        "ready_for_submission": ready_for_submission,
        "administrative_blockers": report["administrative_blocker_count"],
        "report": str(OUT / "submission_readiness.md"),
    }, indent=2))


if __name__ == "__main__":
    main()
