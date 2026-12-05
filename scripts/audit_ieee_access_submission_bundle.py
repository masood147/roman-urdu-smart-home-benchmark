from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path

from docx import Document
from PIL import Image
from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "outputs/submission/ieee_access"
REPORT_DIR = ROOT / "results/submission_prescreen"
ARCHIVE = ROOT / "outputs/submission/Roman_Urdu_Smart_Home_IEEE_Access_Submission.zip"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize(text: str) -> str:
    text = text.casefold().replace("–", "-").replace("—", "-")
    return re.sub(r"[^a-z0-9%]+", " ", text).strip()


def main() -> None:
    required = [
        "Manuscript.docx", "Manuscript.pdf", "Cover_Letter.docx",
        "Cover_Letter.pdf", "gagraphic.jpg", "Submission_Metadata.json",
        "Supplementary_Review_Artifact.zip", "README.md", "SHA256SUMS.json",
    ]
    missing = [name for name in required if not (BUNDLE / name).is_file()]
    if missing:
        raise SystemExit("Missing submission files: " + ", ".join(missing))

    manuscript = Document(BUNDLE / "Manuscript.docx")
    docx_text = "\n".join(p.text for p in manuscript.paragraphs)
    pdf = PdfReader(str(BUNDLE / "Manuscript.pdf"))
    pdf_text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    metadata = json.loads((BUNDLE / "Submission_Metadata.json").read_text(encoding="utf-8"))
    sums = json.loads((BUNDLE / "SHA256SUMS.json").read_text(encoding="utf-8"))
    graphic = Image.open(BUNDLE / "gagraphic.jpg")

    forbidden = [
        "CORRESPONDING AUTHOR PENDING",
        "FUNDING STATUS PENDING",
        "FUNDING AND COMPETING INTERESTS",
        "Individual CRediT-role assignments",
    ]
    anchors = [
        metadata["title"],
        "MUHAMMAD MASOOD",
        "HAFIZ WASIF ALI",
        "HASSAN AHMAD BIN HYDERI",
        "ABSTRACT",
        "INDEX TERMS",
        "INTRODUCTION",
        "DATASET AND TASK",
        "EXPERIMENTAL DESIGN",
        "RESULTS",
        "THREATS TO VALIDITY",
        "DATA AND CODE AVAILABILITY",
        "ACKNOWLEDGMENT",
        "REFERENCES",
        "AUTHOR BIOGRAPHIES",
    ]
    docx_norm, pdf_norm = normalize(docx_text), normalize(pdf_text)
    anchor_checks = {
        anchor: normalize(anchor) in docx_norm and normalize(anchor) in pdf_norm
        for anchor in anchors
    }
    numeric_anchors = [
        "6,000", "500 semantic groups", "4,200", "900 locked-test",
        "98.71%", "11.14%", "Sixty-three of 65", "58 registered internal experiments",
    ]
    numeric_checks = {
        value: normalize(value) in docx_norm and normalize(value) in pdf_norm
        for value in numeric_anchors
    }
    checksum_checks = {}
    for entry in sums:
        path = BUNDLE / entry["file"]
        checksum_checks[entry["file"]] = (
            path.is_file()
            and path.stat().st_size == entry["bytes"]
            and sha256(path) == entry["sha256"]
        )
    with zipfile.ZipFile(BUNDLE / "Supplementary_Review_Artifact.zip") as archive:
        supplementary_crc_ok = archive.testzip() is None
        supplementary_files = len(archive.infolist())

    checks = {
        "required_files_present": not missing,
        "word_under_40_mb": (BUNDLE / "Manuscript.docx").stat().st_size < 40 * 1024 * 1024,
        "pdf_under_40_mb": (BUNDLE / "Manuscript.pdf").stat().st_size < 40 * 1024 * 1024,
        "page_count_under_20": len(pdf.pages) == metadata["pages"] and len(pdf.pages) < 20,
        "keyword_count_3_to_10": 3 <= len(metadata["keywords"]) <= 10,
        "all_core_anchors_match_word_pdf": all(anchor_checks.values()),
        "all_numeric_anchors_match_word_pdf": all(numeric_checks.values()),
        "forbidden_admin_placeholders_absent": not any(item.casefold() in docx_text.casefold() for item in forbidden),
        "graphical_abstract_660_by_295": graphic.size == (660, 295),
        "graphical_abstract_under_45_kb": (BUNDLE / "gagraphic.jpg").stat().st_size < 45_000,
        "supplementary_zip_crc_pass": supplementary_crc_ok,
        "supplementary_zip_has_manifest": any(info.filename.endswith("/MANIFEST.json") for info in zipfile.ZipFile(BUNDLE / "Supplementary_Review_Artifact.zip").infolist()),
        "recorded_checksums_match": all(checksum_checks.values()),
    }
    passed = all(checks.values())
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "passed": passed,
        "checks": checks,
        "anchor_checks": anchor_checks,
        "numeric_anchor_checks": numeric_checks,
        "checksum_checks": checksum_checks,
        "pdf_pages": len(pdf.pages),
        "graphical_abstract_pixels": list(graphic.size),
        "supplementary_files": supplementary_files,
    }
    (REPORT_DIR / "prescreen.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = ["# IEEE Access submission prescreen", "", f"**Overall:** {'PASS' if passed else 'FAIL'}", "", "## Checks", ""]
    lines.extend(f"- {'PASS' if value else 'FAIL'} — {name.replace('_', ' ')}" for name, value in checks.items())
    lines += ["", f"PDF pages: {len(pdf.pages)}", f"Graphical abstract: {graphic.size[0]} × {graphic.size[1]} pixels", f"Supplementary ZIP members: {supplementary_files}"]
    (REPORT_DIR / "prescreen.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if ARCHIVE.exists():
        ARCHIVE.unlink()
    with zipfile.ZipFile(ARCHIVE, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(BUNDLE.iterdir()):
            if path.is_file():
                archive.write(path, Path("IEEE_Access_Submission") / path.name)
        archive.write(REPORT_DIR / "prescreen.md", Path("IEEE_Access_Submission") / "Prescreen_Report.md")
        archive.write(REPORT_DIR / "prescreen.json", Path("IEEE_Access_Submission") / "Prescreen_Report.json")
    print(json.dumps({
        "passed": passed,
        "report": str(REPORT_DIR / "prescreen.md"),
        "archive": str(ARCHIVE),
        "archive_bytes": ARCHIVE.stat().st_size,
        "archive_sha256": sha256(ARCHIVE),
    }, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
