from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT = ROOT / "outputs/manuscript/Roman_Urdu_Smart_Home_IEEE_Access_Experimental_Freeze_Manuscript.docx"
PDF = MANUSCRIPT.with_suffix(".pdf")
ARTIFACT = ROOT / "outputs/reproducibility/Roman_Urdu_Smart_Home_Submission_Review_Artifact.zip"
LETTER_MD = ROOT / "research/ieee_access_cover_letter.md"
OUT = ROOT / "outputs/submission/ieee_access"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def font(size: int, bold: bool = False):
    candidates = [
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def rounded(draw, box, fill, outline="#CBD5E1", radius=12, width=2):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def center(draw, box, text, face, fill="#0F172A"):
    left, top, right, bottom = box
    bounds = draw.multiline_textbbox((0, 0), text, font=face, spacing=3, align="center")
    w, h = bounds[2] - bounds[0], bounds[3] - bounds[1]
    draw.multiline_text(((left + right - w) / 2, (top + bottom - h) / 2), text, font=face, fill=fill, spacing=3, align="center")


def build_graphical_abstract(path: Path) -> None:
    image = Image.new("RGB", (660, 295), "white")
    draw = ImageDraw.Draw(image)
    navy, blue, amber, red, green = "#0F172A", "#0369A1", "#F59E0B", "#DC2626", "#059669"
    draw.rectangle((0, 0, 660, 42), fill=navy)
    center(draw, (12, 2, 648, 40), "GROUP ISOLATION IS NOT ENOUGH", font(21, True), "white")
    rounded(draw, (18, 65, 197, 196), "#EFF6FF", "#93C5FD")
    center(draw, (27, 74, 188, 187), "6,000 commands\n500 semantic groups\nRoman Urdu English", font(15, True), blue)
    rounded(draw, (240, 65, 420, 196), "#ECFDF5", "#6EE7B7")
    center(draw, (249, 74, 411, 187), "98.71%\nfull-operation\nexactness in group CV", font(16, True), green)
    rounded(draw, (463, 65, 642, 196), "#FEF2F2", "#FCA5A5")
    center(draw, (472, 74, 633, 187), "11.14%\ncolloquial family\nheld out", font(16, True), red)
    draw.line((198, 130, 237, 130), fill=amber, width=5)
    draw.polygon([(237, 130), (226, 122), (226, 138)], fill=amber)
    draw.line((421, 130, 460, 130), fill=amber, width=5)
    draw.polygon([(460, 130), (449, 122), (449, 138)], fill=amber)
    rounded(draw, (73, 220, 587, 278), "#FFF7ED", "#FDBA74", radius=10)
    center(draw, (82, 224, 578, 274), "63 of 65 unsafe colloquial executions involved a wrong location", font(15, True), "#9A3412")
    image.save(path, "JPEG", quality=88, optimize=True, progressive=True)


def build_cover_letter(path: Path) -> None:
    lines = LETTER_MD.read_text(encoding="utf-8").splitlines()
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.8)
    section.bottom_margin = Inches(0.8)
    section.left_margin = Inches(0.9)
    section.right_margin = Inches(0.9)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    normal.paragraph_format.space_after = Pt(7)
    normal.paragraph_format.line_spacing = 1.08
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("Cover Letter for IEEE Access")
    run.bold = True
    run.font.name = "Arial"
    run.font.size = Pt(16)
    for raw in lines[2:]:
        text = raw.rstrip()
        if not text:
            continue
        p = doc.add_paragraph()
        if text.endswith("  "):
            text = text[:-2]
        p.add_run(text)
    props = doc.core_properties
    props.title = "Cover Letter for IEEE Access"
    props.author = "Muhammad Masood; Hafiz Wasif Ali; Hassan Ahmad Bin Hyderi"
    doc.save(path)


def main() -> None:
    for required in (MANUSCRIPT, PDF, ARTIFACT, LETTER_MD):
        if not required.is_file():
            raise FileNotFoundError(required)
    OUT.mkdir(parents=True, exist_ok=True)
    targets = {
        "Manuscript.docx": MANUSCRIPT,
        "Manuscript.pdf": PDF,
        "Supplementary_Review_Artifact.zip": ARTIFACT,
    }
    for name, source in targets.items():
        shutil.copy2(source, OUT / name)
    cover = OUT / "Cover_Letter.docx"
    graphic = OUT / "gagraphic.jpg"
    build_cover_letter(cover)
    build_graphical_abstract(graphic)
    metadata = {
        "target_journal": "IEEE Access",
        "manuscript_type": "Research Article",
        "title": "Safety-Aware Roman Urdu-English Smart-Home Command Understanding with Group-Isolated and Human Evaluation",
        "authors_in_order": ["Muhammad Masood", "Hafiz Wasif Ali", "Hassan Ahmad Bin Hyderi"],
        "author_emails": {
            "Muhammad Masood": "masood.da01@gmail.com",
            "Hafiz Wasif Ali": "wasif.alieu@gmail.com",
            "Hassan Ahmad Bin Hyderi": "hassanbinhyderi9211@gmail.com",
        },
        "corresponding_author": "Muhammad Masood",
        "corresponding_author_email": "masood.da01@gmail.com",
        "affiliation": "Department of Data Science, University of Engineering and Technology, Lahore, Pakistan",
        "keywords": ["Code-mixed language", "Internet of Things", "Natural language understanding", "Roman Urdu", "Safety validation", "Smart home", "Support vector machine", "Tool use"],
        "pages": 16,
        "figures": 7,
        "tables": 13,
        "references": 30,
        "supplementary_artifact": "Confidential review artifact with controlled synthetic commands, documentation, configurations, scripts, principal saved outputs, and SHA-256 manifest",
        "claim_boundary": "Participant-authored sampled external performance only; no population-wide or physical-deployment safety claim",
    }
    (OUT / "Submission_Metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    readme = """# IEEE Access submission bundle

Upload `Manuscript.docx` and `Manuscript.pdf` as the matching article source and PDF.
Select `Research Article` and copy the title, author order, affiliation, and keywords
from `Submission_Metadata.json`. Upload `Supplementary_Review_Artifact.zip` as
supplementary material for confidential peer review. Upload `gagraphic.jpg` as the
graphical abstract if the portal requests or permits it. `Cover_Letter.docx` contains
the editor cover letter.

The publisher-owned date, volume, and DOI placeholders in the IEEE template are
intentionally retained. Muhammad Masood is the corresponding author, and the supplied
e-mail addresses for all three authors are included in the manuscript and metadata.
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")
    entries = []
    for path in sorted(OUT.iterdir()):
        if path.is_file() and path.name != "SHA256SUMS.json":
            entries.append({"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)})
    (OUT / "SHA256SUMS.json").write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "files": len(entries) + 1, "graphical_abstract_bytes": graphic.stat().st_size}, indent=2))


if __name__ == "__main__":
    main()
