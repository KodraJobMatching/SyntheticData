"""
CV document renderer.

Turns each candidate JSON into a real CV document (PDF and/or Word) instead of
three bare strings in `cv_text`.

What goes into the document
---------------------------
Only what is already in the candidate record:
  * cv_text.summary                         -> Professional summary (top of the page)
  * cv_text.experience / projects / awards  -> Experience / Projects / Awards and training
                                               (the line-based format written by cv_content.py;
                                               the old one-sentence format is still understood)
  * skills (name + level 1-5)               -> Skills table (level shown as a word)
  * preferences.location                    -> city in the contact line

Added for presentation only (deterministic, seeded, and written to a sidecar
file so you can join it back to the candidate):
  * a synthetic name, an example.com e-mail, a placeholder phone number
  * one of three visual styles (fonts / accent colour / header alignment)

Deliberately NOT in the document:
  * the `disability` description, `at_needs`, capabilities or any PC/OF/WH value
  * anything the generator did not write: no employer names, calendar dates or schools

Run (from the repo root, same convention as candidates.py):
    python generator/cv_documents.py                       # all candidates, PDF + DOCX
    python generator/cv_documents.py . --formats pdf       # PDF only
    python generator/cv_documents.py . --limit 20          # first 20 candidates
    python generator/cv_documents.py . --ids cand_0001 cand_0305
    python generator/cv_documents.py . --anonymous         # no name/e-mail/phone

Requires:  pip install reportlab python-docx pyyaml
Output:    out/cv_documents/pdf/cand_XXXX.pdf
           out/cv_documents/docx/cand_XXXX.docx
           out/cv_documents/cv_identity.json   (sidecar: name, e-mail, style per candidate)
"""

import argparse
import json
import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape

import yaml

from ability_model import rng_for


# ---------------------------------------------------------------------
# Presentation-only identity data (Latin-script, Egyptian names)
# ---------------------------------------------------------------------

FIRST_NAMES = [
    "Ahmed", "Mohamed", "Mahmoud", "Mostafa", "Omar", "Youssef", "Karim",
    "Hossam", "Tarek", "Khaled", "Amr", "Ali", "Hassan", "Ibrahim", "Sherif",
    "Walid", "Essam", "Adel", "Ayman", "Mahmoud",
    "Fatma", "Mona", "Heba", "Nour", "Salma", "Sara", "Rania", "Dina",
    "Yasmin", "Aya", "Mariam", "Nada", "Hanan", "Amira", "Esraa", "Reem",
    "Noha", "Shaimaa", "Doaa", "Marwa",
]

FAMILY_NAMES = [
    "Hassan", "Ibrahim", "Mahmoud", "Abdelrahman", "Sayed", "Farouk", "Fahmy",
    "Mansour", "Salem", "Nasser", "Gaber", "Shaker", "Ragab", "Zaki",
    "Abdelaziz", "Younis", "Saad", "Khalil", "Morsi", "Helmy", "Badawi",
    "Eid", "Soliman", "Fathy", "Lotfy", "Amer", "Hegazy", "Kamel",
    "Metwally", "Radwan",
]

LEVEL_LABELS = {1: "Beginner", 2: "Basic", 3: "Intermediate", 4: "Advanced", 5: "Expert"}

# Three looks. The style is picked per candidate from a seeded stream, so the
# same candidate always gets the same look.
STYLES = [
    {
        "key": "classic",
        "pdf_fonts": ("Times-Roman", "Times-Bold", "Times-Italic"),
        "docx_font": "Times New Roman",
        "accent": "#1F3A5F",
        "align": "center",
        "heading": "rule",
        "name_upper": False,
        "body_pt": 10.5,
    },
    {
        "key": "modern",
        "pdf_fonts": ("Helvetica", "Helvetica-Bold", "Helvetica-Oblique"),
        "docx_font": "Arial",
        "accent": "#0F766E",
        "align": "left",
        "heading": "rule",
        "name_upper": False,
        "body_pt": 10,
    },
    {
        "key": "compact",
        "pdf_fonts": ("Helvetica", "Helvetica-Bold", "Helvetica-Oblique"),
        "docx_font": "Arial",
        "accent": "#374151",
        "align": "left",
        "heading": "tint",
        "name_upper": True,
        "body_pt": 9.5,
    },
]

PAGE_NUMBER_CHAR_THRESHOLD = 3500   # only multi-page-looking CVs get page numbers


# ---------------------------------------------------------------------
# Parsing cv_text
# ---------------------------------------------------------------------
# New format (cv_content.py):  blocks separated by a blank line, each
#     <Title> | <duration>
#     <organisation line>              (optional, experience only)
#     - <bullet>
#     Skills used: a, b
# The old three-sentence format is still understood.

EXP_RE = re.compile(
    r"^Worked as an? (?P<occ>.+?) for approximately (?P<yrs>\d+) years\. "
    r"Experience includes (?P<skills>.+?)\. "
    r"(?P<tail>Worked with colleagues and followed assigned procedures\.)$"
)

PROJ_RE = re.compile(
    r"^(?P<lead>Contributed to a work-related project involving .+?\.) "
    r"(?P<tail>Supported task organisation, documentation, and completion "
    r"of assigned activities\.)$"
)


def pretty_occupation(key):
    return key.replace("_", " ").strip().title()


def capitalise(text):
    text = text.strip()
    return text[:1].upper() + text[1:] if text else text


def plural_years(n):
    return f"Approximately {n} year" + ("" if n == 1 else "s")


def parse_blocks(text):
    """Split block-format text into entries; None when the text is not in that format."""
    blocks = []
    for raw in re.split(r"\n\s*\n", text.strip()):
        lines = [ln.rstrip() for ln in raw.split("\n") if ln.strip()]
        if not lines or " | " not in lines[0] or len(lines[0]) > 120:
            return None
        title, _, meta = lines[0].partition(" | ")
        item = {"heading": title.strip(), "meta": meta.strip(), "subtitle": None,
                "bullets": [], "skills_line": None}
        for line in lines[1:]:
            if line.startswith("- "):
                item["bullets"].append(line[2:].strip())
            elif line.lower().startswith("skills used:"):
                item["skills_line"] = line.split(":", 1)[1].strip()
            elif item["subtitle"] is None and not item["bullets"]:
                item["subtitle"] = line.strip()
            else:
                return None
        blocks.append(item)
    return blocks


def build_sections(candidate):
    """
    Return (job_title, summary, sections, fallbacks).

    Each section is {"heading": str, "items": [...]} or
    {"heading": "Skills", "skills": [(name, level_label), ...]}.
    Each item: {"heading", "meta", "subtitle", "bullets", "skills_line", "paragraphs"}.
    `fallbacks` lists cv_text fields that matched neither format and were
    rendered verbatim as paragraphs (the long-CV edge case).
    """
    cv = candidate.get("cv_text") or {}
    job_title = None
    summary = cv.get("summary") or None
    sections = []
    fallbacks = []

    # Experience
    text = cv.get("experience")
    if text:
        blocks = parse_blocks(text)
        m = EXP_RE.match(text)
        if blocks:
            job_title = blocks[0]["heading"]
            items = blocks
        elif m:                                   # old one-sentence format
            job_title = pretty_occupation(m["occ"])
            bullets = [capitalise(x) for x in m["skills"].split(", ")] + [m["tail"]]
            items = [{"heading": job_title, "meta": plural_years(int(m["yrs"])), "bullets": bullets}]
        else:
            fallbacks.append("experience")
            items = [{"paragraphs": [text]}]
        sections.append({"heading": "Experience", "items": items})

    # Projects
    text = cv.get("projects")
    if text:
        blocks = parse_blocks(text)
        m = PROJ_RE.match(text)
        if blocks:
            items = blocks
        elif m:
            items = [{"heading": "Work project", "bullets": [m["lead"], m["tail"]]}]
        else:
            fallbacks.append("projects")
            items = [{"paragraphs": [text]}]
        sections.append({"heading": "Projects", "items": items})

    # Skills
    skills = candidate.get("skills") or []
    if skills:
        rows = [(capitalise(s["name"]), LEVEL_LABELS.get(s["level"], str(s["level"])))
                for s in skills]
        sections.append({"heading": "Skills", "skills": rows})

    # Awards
    text = cv.get("awards")
    if text:
        lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
        if len(text) <= 600 and all(len(ln) <= 200 for ln in lines):
            items = [{"bullets": [ln[2:] if ln.startswith("- ") else ln for ln in lines]}]
        else:
            fallbacks.append("awards")
            items = [{"paragraphs": [text]}]
        sections.append({"heading": "Awards and training", "items": items})

    return job_title, summary, sections, fallbacks


# ---------------------------------------------------------------------
# Document model
# ---------------------------------------------------------------------

def make_identity(seed, index):
    rng = rng_for(seed, "cand", index, "cv_identity")
    first = rng.choice(FIRST_NAMES)
    family = rng.choice(FAMILY_NAMES)
    email = f"{first}.{family}{index}@example.com".lower()   # index keeps addresses unique
    phone = f"+20 1{rng.choice('0125')} {rng.randint(0, 9999):04d} {rng.randint(0, 9999):04d}"
    return {"name": f"{first} {family}", "email": email, "phone": phone}


def pick_style(seed, index):
    return rng_for(seed, "cand", index, "cv_style").choice(STYLES)


def build_model(candidate, seed, anonymous=False):
    cid = candidate["candidate_id"]
    index = int(cid.split("_")[1])
    style = pick_style(seed, index)
    job_title, summary, sections, fallbacks = build_sections(candidate)

    city = (candidate.get("preferences") or {}).get("location")
    place = f"{city}, Egypt" if city else None

    if anonymous:
        identity = {"name": f"Candidate {cid}", "email": None, "phone": None}
    else:
        identity = make_identity(seed, index)

    contact = [c for c in (identity["email"], identity["phone"], place) if c]

    total_chars = len(summary or "") + sum(
        len(p) for s in sections for it in s.get("items", [])
        for p in it.get("paragraphs", [])
    ) + sum(
        len(b) for s in sections for it in s.get("items", [])
        for b in it.get("bullets", [])
    ) + sum(len(n) for s in sections for n, _ in s.get("skills", []))

    return {
        "candidate_id": cid,
        "name": identity["name"],
        "email": identity["email"],
        "phone": identity["phone"],
        "title": job_title,
        "summary": summary,
        "contact": contact,
        "sections": sections,
        "style": style,
        "paginate": total_chars > PAGE_NUMBER_CHAR_THRESHOLD,
        "fallbacks": fallbacks,
    }


# ---------------------------------------------------------------------
# PDF (reportlab)
# ---------------------------------------------------------------------

def render_pdf(model, path):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfgen import canvas
    from reportlab.platypus import (
        HRFlowable, KeepTogether, ListFlowable, ListItem, Paragraph,
        SimpleDocTemplate, Spacer, Table, TableStyle,
    )

    st = model["style"]
    reg, bold, ital = st["pdf_fonts"]
    accent = colors.HexColor(st["accent"])
    ink = colors.HexColor("#1F2933")
    grey = colors.HexColor("#5B6770")
    line_grey = colors.HexColor("#D5DADF")
    tint = colors.HexColor("#E9ECEF")
    align = TA_CENTER if st["align"] == "center" else TA_LEFT
    pt = st["body_pt"]

    margin = 18 * mm
    # SimpleDocTemplate's frame has 6pt padding on each side; tables must fit inside it
    width = A4[0] - 2 * margin - 12

    body = ParagraphStyle("body", fontName=reg, fontSize=pt, leading=pt * 1.38, textColor=ink)
    name_st = ParagraphStyle("name", fontName=bold, fontSize=24, leading=28,
                             textColor=accent, alignment=align)
    title_st = ParagraphStyle("title", fontName=reg, fontSize=13, leading=17,
                              textColor=grey, alignment=align, spaceBefore=1)
    contact_st = ParagraphStyle("contact", fontName=reg, fontSize=9.5, leading=13,
                                textColor=grey, alignment=align, spaceBefore=4)
    head_st = ParagraphStyle(
        "head", fontName=bold, fontSize=10.5, leading=13, textColor=accent,
        spaceBefore=14, spaceAfter=(7 if st["heading"] == "tint" else 3), keepWithNext=1,
        **({"backColor": tint, "borderPadding": (3, 5, 3, 5),
            "leftIndent": 5, "rightIndent": 5} if st["heading"] == "tint" else {}),
    )
    # Long verbatim text (no bullets) must be allowed to split across pages, so its
    # heading cannot be keep-with-next or the whole block jumps to a fresh page.
    head_free = ParagraphStyle("headfree", parent=head_st, keepWithNext=0)
    item_st = ParagraphStyle("item", fontName=bold, fontSize=pt + 0.5, leading=(pt + 0.5) * 1.35, textColor=ink)
    meta_st = ParagraphStyle("meta", fontName=ital, fontSize=pt, leading=pt * 1.35,
                             textColor=grey, alignment=TA_RIGHT)
    cell_st = ParagraphStyle("cell", fontName=reg, fontSize=pt, leading=pt * 1.3, textColor=ink)
    cell_level = ParagraphStyle("celllevel", parent=cell_st, textColor=grey, alignment=TA_RIGHT)
    sub_st = ParagraphStyle("sub", fontName=reg, fontSize=pt - 0.5, leading=(pt - 0.5) * 1.3,
                            textColor=grey, spaceAfter=2)
    used_st = ParagraphStyle("used", fontName=ital, fontSize=pt - 0.5, leading=(pt - 0.5) * 1.35,
                             textColor=grey, spaceBefore=2)

    def bullets(items):
        return ListFlowable(
            [ListItem(Paragraph(escape(b), body), leftIndent=12) for b in items],
            bulletType="bullet", start="\u2022", leftIndent=12,
            bulletFontName=reg, bulletFontSize=pt,
        )

    story = [Paragraph(escape(model["name"].upper() if st["name_upper"] else model["name"]), name_st)]
    if model["title"]:
        story.append(Paragraph(escape(model["title"]), title_st))
    if model["contact"]:
        story.append(Paragraph(escape("  |  ".join(model["contact"])), contact_st))
    story.append(Spacer(1, 4))
    story.append(HRFlowable(width="100%", thickness=1.2, color=accent, spaceBefore=4, spaceAfter=0))

    if model.get("summary"):
        story.append(Paragraph("PROFESSIONAL SUMMARY", head_st))
        if st["heading"] == "rule":
            story.append(HRFlowable(width="100%", thickness=0.6, color=line_grey,
                                    spaceBefore=0, spaceAfter=5))
        story.append(Paragraph(escape(model["summary"]), body))

    for section in model["sections"]:
        verbatim = "items" in section and not any(i.get("bullets") for i in section["items"])
        story.append(Paragraph(escape(section["heading"].upper()),
                               head_free if verbatim else head_st))
        if st["heading"] == "rule":
            story.append(HRFlowable(width="100%", thickness=0.6, color=line_grey,
                                    spaceBefore=0, spaceAfter=5))

        if "skills" in section:
            rows = [[Paragraph(escape(n), cell_st), Paragraph(escape(lv), cell_level)]
                    for n, lv in section["skills"]]
            tbl = Table(rows, colWidths=[width * 0.72, width * 0.28], hAlign="LEFT")
            tbl.setStyle(TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LINEBELOW", (0, 0), (-1, -1), 0.4, line_grey),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ]))
            story.append(tbl)
            continue

        for item in section["items"]:
            block = []
            if item.get("heading"):
                head_row = Table(
                    [[Paragraph(escape(item["heading"]), item_st),
                      Paragraph(escape(item.get("meta", "")), meta_st)]],
                    colWidths=[width * 0.62, width * 0.38], hAlign="LEFT",
                )
                head_row.setStyle(TableStyle([
                    ("VALIGN", (0, 0), (-1, -1), "BOTTOM"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                    ("TOPPADDING", (0, 0), (-1, -1), 0),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ]))
                block.append(head_row)
            if item.get("subtitle"):
                block.append(Paragraph(escape(item["subtitle"]), sub_st))
            if item.get("bullets"):
                block.append(bullets(item["bullets"]))
            if item.get("skills_line"):
                block.append(Paragraph("Skills used: " + escape(item["skills_line"]), used_st))
            for para in item.get("paragraphs", []):
                block.append(Paragraph(escape(para), body))
            # Short entries stay on one page; long verbatim text is allowed to flow.
            if item.get("bullets"):
                story.append(KeepTogether(block))
            else:
                story.extend(block)
            story.append(Spacer(1, 4))

    class NumberedCanvas(canvas.Canvas):
        """Adds 'Page x of y' only to CVs long enough to span pages."""
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self._states = []

        def showPage(self):
            self._states.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            total = len(self._states)
            for state in self._states:
                self.__dict__.update(state)
                if model["paginate"] and total > 1:
                    self.setFont("Helvetica", 8)
                    self.setFillColor(grey)
                    self.drawCentredString(A4[0] / 2, 9 * mm, f"Page {self._pageNumber} of {total}")
                super().showPage()
            super().save()

    doc = SimpleDocTemplate(
        str(path), pagesize=A4,
        leftMargin=margin, rightMargin=margin, topMargin=16 * mm, bottomMargin=16 * mm,
        title=f"CV - {model['name']}", author=model["name"],
        subject="Synthetic CV (test data, not a real person)",
        keywords=model["candidate_id"],
    )
    doc.build(story, canvasmaker=NumberedCanvas)


# ---------------------------------------------------------------------
# DOCX (python-docx)
# ---------------------------------------------------------------------

def render_docx(model, path):
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Mm, Pt, RGBColor

    st = model["style"]
    font = st["docx_font"]
    accent = RGBColor.from_string(st["accent"].lstrip("#"))
    grey = RGBColor.from_string("5B6770")
    ink = RGBColor.from_string("1F2933")
    pt = st["body_pt"]
    align = WD_ALIGN_PARAGRAPH.CENTER if st["align"] == "center" else WD_ALIGN_PARAGRAPH.LEFT
    text_width = Mm(174)

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Mm(210), Mm(297)
    sec.left_margin = sec.right_margin = Mm(18)
    sec.top_margin = sec.bottom_margin = Mm(16)

    def set_font(style):
        style.font.name = font
        rpr = style.element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.append(rfonts)
        for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            rfonts.attrib.pop(qn(attr), None)
        for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rfonts.set(qn(attr), font)

    normal = doc.styles["Normal"]
    set_font(normal)
    normal.font.size = Pt(pt)
    normal.font.color.rgb = ink
    normal.paragraph_format.space_after = Pt(2)
    normal.paragraph_format.line_spacing = 1.15

    bullet_style = doc.styles["List Bullet"]
    set_font(bullet_style)
    bullet_style.font.size = Pt(pt)
    bullet_style.paragraph_format.space_after = Pt(1)

    h1 = doc.styles["Heading 1"]
    set_font(h1)
    h1.font.size = Pt(10.5)
    h1.font.bold = True
    h1.font.color.rgb = accent
    h1.paragraph_format.space_before = Pt(12)
    h1.paragraph_format.space_after = Pt(4)
    h1.paragraph_format.keep_with_next = True

    PPR_ORDER = [
        "pStyle", "keepNext", "keepLines", "pageBreakBefore", "framePr", "widowControl",
        "numPr", "suppressLineNumbers", "pBdr", "shd", "tabs", "suppressAutoHyphens",
        "kinsoku", "wordWrap", "overflowPunct", "topLinePunct", "autoSpaceDE",
        "autoSpaceDN", "bidi", "adjustRightInd", "snapToGrid", "spacing", "ind",
        "contextualSpacing", "mirrorIndents", "suppressOverlap", "jc", "textDirection",
        "textAlignment", "textboxTightWrap", "outlineLvl", "divId", "cnfStyle", "rPr",
        "sectPr", "pPrChange",
    ]

    def ppr_insert(paragraph, el):
        """Insert a w:pPr child at its schema position (Word is strict about order)."""
        ppr = paragraph._p.get_or_add_pPr()
        idx = PPR_ORDER.index(el.tag.split("}")[1])
        for child in ppr:
            name = child.tag.split("}")[1]
            if name in PPR_ORDER and PPR_ORDER.index(name) > idx:
                child.addprevious(el)
                return
        ppr.append(el)

    def border(paragraph, side, color, size=6, space=1):
        ppr = paragraph._p.get_or_add_pPr()
        pbdr = ppr.find(qn("w:pBdr"))
        if pbdr is None:
            pbdr = OxmlElement("w:pBdr")
            ppr_insert(paragraph, pbdr)
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(size))
        el.set(qn("w:space"), str(space))
        el.set(qn("w:color"), color)
        pbdr.append(el)

    def shade(paragraph, fill):
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), fill)
        ppr_insert(paragraph, shd)

    def run(paragraph, text, size=None, bold=False, italic=False, color=None):
        r = paragraph.add_run(text)
        r.bold, r.italic = bold, italic
        if size:
            r.font.size = Pt(size)
        if color is not None:
            r.font.color.rgb = color
        return r

    # Header
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_after = Pt(0)
    run(p, model["name"].upper() if st["name_upper"] else model["name"], 24, bold=True, color=accent)
    if model["title"]:
        p = doc.add_paragraph()
        p.alignment = align
        p.paragraph_format.space_after = Pt(0)
        run(p, model["title"], 13, color=grey)
    if model["contact"]:
        p = doc.add_paragraph()
        p.alignment = align
        p.paragraph_format.space_before = Pt(3)
        run(p, "  |  ".join(model["contact"]), 9.5, color=grey)
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(0)
    border(p, "bottom", st["accent"].lstrip("#"), size=10, space=1)
    p.paragraph_format.line_spacing = Pt(2)

    def heading(text):
        h = doc.add_paragraph(text.upper(), style="Heading 1")
        if st["heading"] == "rule":
            border(h, "bottom", "D5DADF", size=4, space=2)
        else:
            # Same-colour borders thicken the shaded bar; indents keep the bar
            # inside the margins and the text inset from its edges.
            shade(h, "E9ECEF")
            for side, space in (("top", 3), ("left", 5), ("bottom", 3), ("right", 5)):
                border(h, side, "E9ECEF", size=4, space=space)
            h.paragraph_format.left_indent = Pt(5)
            h.paragraph_format.right_indent = Pt(5)
            h.paragraph_format.space_before = Pt(14)
            h.paragraph_format.space_after = Pt(8)

    if model.get("summary"):
        heading("Professional summary")
        doc.add_paragraph(model["summary"])

    for section in model["sections"]:
        heading(section["heading"])

        if "skills" in section:
            tbl = doc.add_table(rows=len(section["skills"]), cols=2)
            tbl.autofit = False
            tblpr = tbl._tbl.tblPr
            mar = OxmlElement("w:tblCellMar")
            for side in ("left", "right"):
                el = OxmlElement(f"w:{side}")
                el.set(qn("w:w"), "0")
                el.set(qn("w:type"), "dxa")
                mar.append(el)
            ind = OxmlElement("w:tblInd")
            ind.set(qn("w:w"), "0")
            ind.set(qn("w:type"), "dxa")
            # tblPr order: ... tblInd, tblBorders, shd, tblLayout, tblCellMar, tblLook
            look, layout = tblpr.find(qn("w:tblLook")), tblpr.find(qn("w:tblLayout"))
            if look is not None:
                look.addprevious(mar)
            else:
                tblpr.append(mar)
            (layout if layout is not None else mar).addprevious(ind)
            widths = (Mm(124), Mm(50))
            for row, (nm, lv) in zip(tbl.rows, section["skills"]):
                for cell, w in zip(row.cells, widths):
                    cell.width = w
                    tcpr = cell._tc.get_or_add_tcPr()
                    borders = OxmlElement("w:tcBorders")
                    bottom = OxmlElement("w:bottom")
                    bottom.set(qn("w:val"), "single")
                    bottom.set(qn("w:sz"), "4")
                    bottom.set(qn("w:color"), "D5DADF")
                    borders.append(bottom)
                    tcpr.append(borders)
                left, right = row.cells[0].paragraphs[0], row.cells[1].paragraphs[0]
                left.paragraph_format.space_after = right.paragraph_format.space_after = Pt(2)
                left.paragraph_format.space_before = right.paragraph_format.space_before = Pt(2)
                run(left, nm)
                right.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                run(right, lv, color=grey)
            continue

        for item in section["items"]:
            if item.get("heading"):
                p = doc.add_paragraph()
                p.paragraph_format.keep_with_next = True
                p.paragraph_format.tab_stops.add_tab_stop(text_width, WD_TAB_ALIGNMENT.RIGHT)
                run(p, item["heading"], pt + 0.5, bold=True)
                if item.get("meta"):
                    run(p, "\t")
                    run(p, item["meta"], italic=True, color=grey)
            if item.get("subtitle"):
                p = doc.add_paragraph()
                p.paragraph_format.keep_with_next = True
                run(p, item["subtitle"], pt - 0.5, color=grey)
            for b in item.get("bullets", []):
                doc.add_paragraph(b, style="List Bullet")
            if item.get("skills_line"):
                p = doc.add_paragraph()
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.space_after = Pt(6)
                run(p, "Skills used: " + item["skills_line"], pt - 0.5, italic=True, color=grey)
            for para in item.get("paragraphs", []):
                doc.add_paragraph(para)

    if model["paginate"]:
        def field(paragraph, code):
            """Complex field (begin / instr / separate / result / end), every run formatted 8pt grey."""
            def piece(build):
                r = paragraph.add_run()
                r.font.size, r.font.color.rgb = Pt(8), grey
                r._r.append(build())
            def fld(kind):
                el = OxmlElement("w:fldChar")
                el.set(qn("w:fldCharType"), kind)
                return el
            def instr():
                el = OxmlElement("w:instrText")
                el.set(qn("xml:space"), "preserve")
                el.text = f" {code} "
                return el
            def result():
                el = OxmlElement("w:t")
                el.text = "1"
                return el
            for build in (lambda: fld("begin"), instr, lambda: fld("separate"), result,
                          lambda: fld("end")):
                piece(build)

        fp = sec.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run(fp, "Page ", 8, color=grey)
        field(fp, "PAGE")
        run(fp, " of ", 8, color=grey)
        field(fp, "NUMPAGES")

    # python-docx's default template writes <w:zoom w:val="bestFit"/> without the
    # required w:percent; Word tolerates it but strict validators do not.
    zoom = doc.settings.element.find(qn("w:zoom"))
    if zoom is not None and zoom.get(qn("w:percent")) is None:
        zoom.set(qn("w:percent"), "100")

    props = doc.core_properties
    props.title = f"CV - {model['name']}"
    props.author = model["name"]
    props.subject = "Synthetic CV (test data, not a real person)"
    props.keywords = model["candidate_id"]
    props.comments = "Generated by generator/cv_documents.py"
    doc.save(str(path))


# ---------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------

def load_seed(root):
    cfg_path = root / "registry" / "config.yaml"
    if cfg_path.exists():
        with open(cfg_path, encoding="utf-8") as f:
            return (yaml.safe_load(f) or {}).get("seed", 42)
    return 42


def generate_documents(root, candidates_dir, out_dir, formats, limit=None,
                       ids=None, anonymous=False):
    seed = load_seed(root)
    files = sorted(candidates_dir.glob("cand_*.json"))
    if ids:
        wanted = set(ids)
        files = [f for f in files if f.stem in wanted]
    if limit:
        files = files[:limit]
    if not files:
        sys.exit(f"No candidate files found in {candidates_dir}")

    for fmt in formats:
        (out_dir / fmt).mkdir(parents=True, exist_ok=True)

    sidecar = {}
    fallback_log = {}

    for f in files:
        with open(f, encoding="utf-8") as fh:
            candidate = json.load(fh)
        model = build_model(candidate, seed, anonymous=anonymous)
        cid = model["candidate_id"]

        if "pdf" in formats:
            render_pdf(model, out_dir / "pdf" / f"{cid}.pdf")
        if "docx" in formats:
            render_docx(model, out_dir / "docx" / f"{cid}.docx")

        sidecar[cid] = {
            "name": model["name"],
            "email": model["email"],
            "phone": model["phone"],
            "style": model["style"]["key"],
            "sections": [s["heading"] for s in model["sections"]],
        }
        if model["fallbacks"]:
            fallback_log[cid] = model["fallbacks"]

    with open(out_dir / "cv_identity.json", "w", encoding="utf-8") as fh:
        json.dump({"seed": seed, "anonymous": anonymous, "candidates": sidecar},
                  fh, indent=2, ensure_ascii=False)

    empty = [c for c, v in sidecar.items() if not v["sections"]]
    print(f"Rendered {len(files)} candidates -> {out_dir}  ({', '.join(formats)})")
    print(f"CVs with no content sections (empty cv_text and no skills): {len(empty)}")
    if fallback_log:
        print("Rendered verbatim (text did not match the generator template):")
        for cid, fields in fallback_log.items():
            print(f"  {cid}: {', '.join(fields)}")


def main():
    ap = argparse.ArgumentParser(description="Render candidate CVs as PDF / Word documents.")
    ap.add_argument("root", nargs="?", default=".", help="repo root (default: .)")
    ap.add_argument("--formats", nargs="+", choices=["pdf", "docx"], default=["pdf", "docx"])
    ap.add_argument("--candidates-dir", default=None,
                    help="default: <root>/Final Data/candidates")
    ap.add_argument("--out", default=None, help="default: <root>/out/cv_documents")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ids", nargs="+", default=None, help="only these candidate ids")
    ap.add_argument("--anonymous", action="store_true",
                    help="no synthetic name/e-mail/phone; header shows the candidate id")
    args = ap.parse_args()

    root = Path(args.root)
    generate_documents(
        root,
        Path(args.candidates_dir) if args.candidates_dir else root / "Final Data" / "candidates",
        Path(args.out) if args.out else root / "out" / "cv_documents",
        args.formats, args.limit, args.ids, args.anonymous,
    )


if __name__ == "__main__":
    main()
