"""Run deterministic structural checks on the generated IEEE Access manuscript."""

from __future__ import annotations

import json
import re
from pathlib import Path

from docx import Document


ROOT = Path(__file__).resolve().parents[1]
DOCX = ROOT / "outputs" / "manuscript" / "Roman_Urdu_Smart_Home_IEEE_Access_Experimental_Freeze_Manuscript.docx"


def main() -> int:
    doc = Document(DOCX)
    paragraphs = [paragraph.text.strip() for paragraph in doc.paragraphs]
    text = "\n".join(paragraphs)
    abstract = next(item.removeprefix("ABSTRACT ") for item in paragraphs if item.startswith("ABSTRACT "))
    references = [paragraph.text.strip() for paragraph in doc.paragraphs if paragraph.style.name == "References"]
    citation_numbers = [int(value) for value in re.findall(r"\[(\d+)\]", text)]
    biographies = [item for item in paragraphs if item.startswith(("MUHAMMAD MASOOD is", "HAFIZ WASIF ALI is", "HASSAN AHMAD BIN HYDERI is"))]
    report = {
        "docx": str(DOCX),
        "file_size_bytes": DOCX.stat().st_size,
        "abstract_words": len(abstract.split()),
        "abstract_within_ieee_150_250": 150 <= len(abstract.split()) <= 250,
        "reference_count": len(references),
        "highest_citation_number": max(citation_numbers, default=0),
        "citation_numbers_within_reference_list": max(citation_numbers, default=0) <= len(references),
        "author_biographies": len(biographies),
        "tables": len(doc.tables),
        "figures": len(doc.inline_shapes),
        "consent_statement_present": "Recorded consent was Yes for all 1,000" in text,
        "human_oversight_statement_present": any(term in text.casefold() for term in ("institutional review board", "ethics committee", "ethics review", "formal review")),
        "ai_disclosure_present": "OpenAI Codex" in text and "ACKNOWLEDGMENT" in text,
        "stale_no_human_claim_present": "No genuine human-authored" in text or "no end-user commands were collected" in text.casefold(),
        "placeholder_tokens": sorted(set(re.findall(r"\b(?:TODO|TBD|PLACEHOLDER)\b", text, flags=re.I))),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
