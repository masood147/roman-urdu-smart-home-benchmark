"""Audit experiment integrity, evidence tiers, and publication-claim readiness."""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REGISTRY_DIR = ROOT / "results/phase2/experiment_registry_v1_2"
REGISTRY = REGISTRY_DIR / "experiment_registry.json"
DATA_FREEZE = ROOT / "data/v1_2/frozen/synthetic_v1_2_freeze_1/freeze_manifest.json"
DIAGNOSTIC_AUDIT = ROOT / "data/v1_2/diagnostics/validation_robustness_v1/audit.json"
CANDIDATE_AUDIT = ROOT / "results/phase2/grounded_char_svm_policy_v1_candidate_freeze/audit.json"
CANDIDATE_CONFIG = ROOT / "config/grounded_char_svm_policy_v1_candidate.json"
POLICY = ROOT / "config/virtual_home_v1_0_candidate.json"
MANUSCRIPT = ROOT / "outputs/manuscript/Roman_Urdu_Smart_Home_IEEE_Access_Experimental_Freeze_Manuscript.docx"
ANNOTATOR_A = Path(r"C:\Users\HisabOne (PVT) LTD\Downloads\Annotator_A_Completed.xlsx")
ANNOTATOR_B = Path(r"C:\Users\HisabOne (PVT) LTD\Downloads\Annotator_B_Completed.xlsx")
ANNOTATION_MANIFEST = ROOT / "results/human_external_validation/annotation_agreement_300_v1/manifest.json"
HUMAN_PRIMARY = ROOT / "results/human_external_validation/full_operation_300_v1/summary.json"
HUMAN_INCLUSIVE = ROOT / "results/human_external_validation/full_operation_300_all_sensitivity_v1/summary.json"
OUTPUT = ROOT / "results/phase2/experiment_completeness_audit_v1_2"


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    registry = json.loads(REGISTRY.read_text(encoding="utf-8")); entries = registry["experiments"]
    freeze = json.loads(DATA_FREEZE.read_text(encoding="utf-8"))
    diagnostic = json.loads(DIAGNOSTIC_AUDIT.read_text(encoding="utf-8"))
    candidate_audit = json.loads(CANDIDATE_AUDIT.read_text(encoding="utf-8"))
    candidate = json.loads(CANDIDATE_CONFIG.read_text(encoding="utf-8"))
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    annotation_manifest = json.loads(ANNOTATION_MANIFEST.read_text(encoding="utf-8"))
    artifact_checks = []
    for entry in entries:
        path = ROOT / entry["artifact"]
        artifact_checks.append({"id": entry["id"], "exists": path.is_file(),
                                "hash_match": path.is_file() and digest(path) == entry["artifact_sha256"]})
    tier_counts = {tier: sum(e["tier"] == tier for e in entries) for tier in registry["tier_definitions"]}
    with (REGISTRY_DIR / "experiment_registry.csv").open(encoding="utf-8", newline="") as handle:
        registry_csv_rows = len(list(csv.DictReader(handle)))
    checks = {
        "all_registry_artifacts_exist": all(x["exists"] for x in artifact_checks),
        "all_registry_artifact_hashes_match": all(x["hash_match"] for x in artifact_checks),
        "registry_json_csv_count_match": len(entries) == registry_csv_rows,
        "evidence_tiers_present": all(tier_counts.get(tier, 0) > 0 for tier in registry["tier_definitions"]),
        "dataset_total_is_6000": freeze["development"]["commands"] + freeze["held_out_test"]["commands"] == 6000,
        "development_count_is_5100": freeze["development"]["commands"] == 5100,
        "held_out_count_is_900_and_locked": freeze["held_out_test"]["commands"] == 900 and freeze["held_out_test"]["locked"] is True,
        "diagnostic_audit_passed": diagnostic["passed"] is True and diagnostic["rows"] == 450 and diagnostic["held_out_test_accessed"] is False,
        "candidate_freeze_audit_passed": candidate_audit["passed"] is True,
        "candidate_independent_confirmation_false": candidate_audit["independent_confirmation_completed"] is False,
        "candidate_guardrail_prohibits_test_consumption": any("No remaining held-out test" in text for text in candidate["guardrails"]),
        "all_human_authored_flags_false": all(entry["human_authored_data"] is False for entry in entries),
        "independent_annotator_files_match_frozen_hashes": (
            ANNOTATOR_A.is_file() and ANNOTATOR_B.is_file()
            and digest(ANNOTATOR_A) == annotation_manifest["annotator_A_sha256"]
            and digest(ANNOTATOR_B) == annotation_manifest["annotator_B_sha256"]
        ),
        "human_primary_and_inclusive_results_exist": HUMAN_PRIMARY.is_file() and HUMAN_INCLUSIVE.is_file(),
        "protected_test_not_used_by_new_diagnostics": all("protected_test_read" not in json.loads((ROOT / e["artifact"]).read_text(encoding="utf-8")) or json.loads((ROOT / e["artifact"]).read_text(encoding="utf-8")).get("protected_test_read") is False for e in entries if e["tier"] != "A-confirmatory"),
    }
    risks = [
        {"severity": "high", "risk": "The official human-subject ethics/oversight determination is not recorded in the project files.",
         "required_handling": "Obtain and report the institutional approval, exemption, or no-review determination before submission."},
        {"severity": "medium", "risk": "Frozen candidate v1 was composed after validation outcomes and lacks independent confirmation.",
         "required_handling": "Report candidate architecture and CV as exploratory/internal corroboration, not final held-out performance."},
        {"severity": "medium", "risk": f"Virtual-home ontology status is '{policy['status']}'.",
         "required_handling": "Describe it as a researcher-defined experimental ontology; do not claim external validation."},
        {"severity": "medium", "risk": "Parameter values come from a finite template-controlled ontology.",
         "required_handling": "State that perfect/near-perfect parameter extraction may not generalize to arbitrary values."},
        {"severity": "medium", "risk": "Classical batch latency and LLM sequential request latency use different measurement modes.",
         "required_handling": "Keep batch-amortized and single-request comparisons explicitly separated."},
        {"severity": "medium", "risk": "External participant-authored evaluation covers the two frozen character systems, not a transformer system.",
         "required_handling": "Limit the external conclusion to the evaluated systems and retain transformer comparisons as internal development evidence."},
        {"severity": "low", "risk": "Exploratory analyses outnumber confirmatory evaluations.",
         "required_handling": "Use evidence tiers and avoid presenting post-hoc p-values as confirmation."},
    ]
    newest_artifact_mtime = max((ROOT / e["artifact"]).stat().st_mtime for e in entries)
    manuscript_stale = MANUSCRIPT.is_file() and MANUSCRIPT.stat().st_mtime < newest_artifact_mtime
    required_next_actions = [
        "Generate final publication figures and consolidated tables from registered artifacts.",
        "Resume the IEEE Access manuscript and update methods/results without changing frozen experimental outputs.",
        "Reconcile every numerical manuscript claim against the registry artifact hash and evidence tier.",
        "Preserve the separation between the synthetic benchmark and participant-authored external evaluation in every claim.",
        "Insert the verified institutional ethics/oversight determination before submission.",
        "Do not consume the remaining locked held-out data for candidate v1.",
    ]
    audit = {
        "audit_id": "experiment-completeness-v1.2", "generated_utc": datetime.now(timezone.utc).isoformat(),
        "experiments": len(entries), "tier_counts": tier_counts, "checks": checks,
        "all_integrity_checks_passed": all(checks.values()), "artifact_checks": artifact_checks,
        "publication_risks": risks, "manuscript_predates_latest_results": manuscript_stale,
        "experimental_phase_status": "complete_for_reported_synthetic_and_external_scope",
        "required_next_actions": required_next_actions,
    }
    audit_path = OUTPUT / "audit.json"; audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    lines = ["# Experiment completeness and claim-safety audit", "",
             f"- Experiments registered: {len(entries)}", f"- Evidence tiers: {tier_counts}",
             f"- Integrity checks passed: {audit['all_integrity_checks_passed']}",
             f"- Experimental phase: `{audit['experimental_phase_status']}`",
             f"- Manuscript predates latest results: {manuscript_stale}", "", "## Publication risks", ""]
    for item in risks: lines.append(f"- **{item['severity'].upper()}** — {item['risk']} {item['required_handling']}")
    lines.extend(["", "## Required next actions", ""] + [f"{i}. {action}" for i, action in enumerate(required_next_actions, 1)])
    report_path = OUTPUT / "audit.md"; report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = {"registry_sha256": digest(REGISTRY), "audit_sha256": digest(audit_path),
                "report_sha256": digest(report_path), "runner_sha256": digest(Path(__file__))}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"experiments": len(entries), "tier_counts": tier_counts,
                      "all_integrity_checks_passed": audit["all_integrity_checks_passed"],
                      "experimental_phase_status": audit["experimental_phase_status"],
                      "manuscript_predates_latest_results": manuscript_stale,
                      "risk_counts": {level: sum(r["severity"] == level for r in risks) for level in ("high", "medium", "low")}}, indent=2))


if __name__ == "__main__": main()
