"""Convert docs/SIGNOVA_FULL_DOCUMENTATION.md into a styled Word (.docx) document."""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
MD_PATH = ROOT / "docs" / "SIGNOVA_FULL_DOCUMENTATION.md"
DOCX_PATH = ROOT / "docs" / "SIGNOVA_FULL_DOCUMENTATION.docx"
LOGO_PATH = ROOT / "docs" / "assets" / "signova_logo.jpg"


def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_paragraph_shading(paragraph, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    paragraph._p.get_or_add_pPr().append(shading)


def set_table_borders(table) -> None:
    tbl_pr = table._tbl.tblPr
    borders = parse_xml(
        f"<w:tblBorders {nsdecls('w')}>"
        '<w:top w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tbl_pr.append(borders)


def add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run_left = p.add_run("SIGNOVA — Complete Technical Documentation   |   Page ")
    run_left.font.size = Pt(9)
    run_left.font.color.rgb = RGBColor(100, 116, 139)

    fld_simple = OxmlElement("w:fldSimple")
    fld_simple.set(qn("w:instr"), "PAGE")
    p._p.append(fld_simple)


def add_formatted_runs(
    paragraph, text: str, base_size: int = 10, base_color: RGBColor | None = None
) -> None:
    """Parse basic markdown inline formatting (**bold**, `code`, [link](url), LaTeX arrows)."""
    cleaned = (
        text.replace("$\\leftrightarrow$", "↔")
        .replace("$\\rightarrow$", "→")
        .replace("$\\times$", "×")
    )
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    parts = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", cleaned)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            run.bold = True
            run.font.size = Pt(base_size)
            if base_color:
                run.font.color.rgb = base_color
        elif part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(max(base_size - 1, 8))
            run.font.color.rgb = RGBColor(15, 118, 110)
        else:
            run = paragraph.add_run(part)
            run.font.size = Pt(base_size)
            if base_color:
                run.font.color.rgb = base_color


def build_docx() -> Path:
    doc = Document()

    for section in doc.sections:
        section.top_margin = Inches(0.8)
        section.bottom_margin = Inches(0.8)
        section.left_margin = Inches(0.85)
        section.right_margin = Inches(0.85)
        add_page_number_footer(section)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10.5)
    normal_style.font.color.rgb = RGBColor(30, 41, 59)

    # --- Cover Page ---
    if LOGO_PATH.is_file():
        p_logo = doc.add_paragraph()
        p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_logo.paragraph_format.space_before = Pt(36)
        p_logo.add_run().add_picture(str(LOGO_PATH), width=Inches(2.3))

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(18)
    r_title = p_title.add_run("SIGNOVA")
    r_title.bold = True
    r_title.font.size = Pt(34)
    r_title.font.color.rgb = RGBColor(11, 16, 32)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(24)
    r_sub = p_sub.add_run(
        "Complete Technical Documentation\n"
        "Multimodal Bidirectional Sign Language & Assistive Communication Platform"
    )
    r_sub.font.size = Pt(14)
    r_sub.font.color.rgb = RGBColor(71, 85, 105)

    meta_tbl = doc.add_table(rows=4, cols=2)
    meta_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(meta_tbl)
    meta_rows = [
        ("Repository", "SIGNOVA-Team/SIGNOVA (main)"),
        (
            "Primary / Secondary Pairs",
            "ESL ↔ ar-EG  |  ASL ↔ en  |  ArSL (Research Isolated, ADR-001)",
        ),
        ("Team Lead & NLP", "Mohammed Wael"),
        (
            "Engineering Team",
            "Mohamed Tamer, Radwa Sayed, Logain Mohamed, Nouran Ibrahim (Data/ML) · Roaa Elaaser (CV)",
        ),
    ]
    for r_idx, (k, v) in enumerate(meta_rows):
        row = meta_tbl.rows[r_idx]
        set_cell_shading(row.cells[0], "F1F5F9")
        p0 = row.cells[0].paragraphs[0]
        r0 = p0.add_run(k)
        r0.bold = True
        r0.font.size = Pt(10)
        p1 = row.cells[1].paragraphs[0]
        r1 = p1.add_run(v)
        r1.font.size = Pt(10)

    doc.add_page_break()

    # --- Parse Markdown Body ---
    lines = MD_PATH.read_text(encoding="utf-8").splitlines()
    in_code = False
    code_lines: list[str] = []
    table_lines: list[str] = []
    skip_header_html = False

    def flush_code() -> None:
        if not code_lines:
            return
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.2)
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(8)
        set_paragraph_shading(p, "F1F5F9")
        run = p.add_run("\n".join(code_lines))
        run.font.name = "Consolas"
        run.font.size = Pt(8.5)
        run.font.color.rgb = RGBColor(15, 23, 42)
        code_lines.clear()

    def flush_table() -> None:
        if len(table_lines) < 2:
            table_lines.clear()
            return
        parsed_rows = []
        for idx, raw in enumerate(table_lines):
            if (
                idx == 1
                and set(raw.replace("|", "").replace(":", "").replace("-", "").strip()) == set()
            ):
                continue
            cells = [c.strip() for c in raw.strip().strip("|").split("|")]
            parsed_rows.append(cells)
        table_lines.clear()
        if not parsed_rows:
            return
        ncols = max(len(r) for r in parsed_rows)
        tbl = doc.add_table(rows=len(parsed_rows), cols=ncols)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_table_borders(tbl)
        for r_i, row_vals in enumerate(parsed_rows):
            for c_i in range(ncols):
                cell = tbl.rows[r_i].cells[c_i]
                val = row_vals[c_i] if c_i < len(row_vals) else ""
                p = cell.paragraphs[0]
                p.paragraph_format.space_before = Pt(3)
                p.paragraph_format.space_after = Pt(3)
                if r_i == 0:
                    set_cell_shading(cell, "0F172A")
                    add_formatted_runs(
                        p, f"**{val}**", base_size=9, base_color=RGBColor(248, 250, 252)
                    )
                else:
                    if r_i % 2 == 0:
                        set_cell_shading(cell, "F8FAFC")
                    add_formatted_runs(p, val, base_size=9, base_color=RGBColor(30, 41, 59))
        sp = doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(4)

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("<p align="):
            skip_header_html = True
            continue
        if skip_header_html:
            if stripped == "</p>":
                skip_header_html = False
            continue

        if stripped.startswith("```"):
            flush_table()
            if in_code:
                flush_code()
                in_code = False
            else:
                in_code = True
            continue

        if in_code:
            code_lines.append(line)
            continue

        if stripped.startswith("|") and "|" in stripped[1:]:
            table_lines.append(stripped)
            continue
        if table_lines:
            flush_table()

        if not stripped or stripped == "---":
            continue

        if stripped.startswith("# "):
            # Skip duplicate top title since we added cover page
            continue
        if stripped.startswith("## "):
            h = doc.add_heading(stripped[3:], level=1)
            for r in h.runs:
                r.font.color.rgb = RGBColor(11, 16, 32)
                r.font.size = Pt(16)
            continue
        if stripped.startswith("### "):
            h = doc.add_heading(stripped[4:], level=2)
            for r in h.runs:
                r.font.color.rgb = RGBColor(8, 145, 178)
                r.font.size = Pt(13)
            continue

        if stripped.startswith("- ") or stripped.startswith("* "):
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.space_after = Pt(3)
            add_formatted_runs(p, stripped[2:], base_size=10)
            continue

        num_match = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if num_match:
            p = doc.add_paragraph(style="List Number")
            p.paragraph_format.space_after = Pt(3)
            add_formatted_runs(p, num_match.group(2), base_size=10)
            continue

        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(5)
        add_formatted_runs(p, stripped, base_size=10.5)

    flush_table()
    flush_code()

    # --- Visual Demo Appendix (Live Localhost Screenshots & Demo Video Reference) ---
    demo_shots = [
        (
            ROOT / "docs" / "assets" / "demo_1_arabsign_s2t.png",
            "Figure 1: Sign-to-Text Studio — Live FastAPI session with ArabSign (ArSL) recognition & Browser Web Speech TTS.",
        ),
        (
            ROOT / "docs" / "assets" / "demo_2_wlasl_s2t.png",
            "Figure 2: Sign-to-Text Studio — WLASL-2000 (ASL) Transformer top-k prediction.",
        ),
        (
            ROOT / "docs" / "assets" / "demo_3_text_to_sign.png",
            "Figure 3: Text-to-Sign Studio — Live /api/v1/nlp/text-to-sign response with Arabic linguistic analysis & AvatarPayload IR.",
        ),
        (
            ROOT / "docs" / "assets" / "demo_4_benchmarks.png",
            "Figure 4: Multi-Track Benchmarks Dashboard covering all 5 ML tracks.",
        ),
        (
            ROOT / "docs" / "assets" / "demo_5_api_team.png",
            "Figure 5: Engineering Team & Live /api/v1/nlp/capabilities Governance Probe.",
        ),
    ]
    if any(p.is_file() for p, _ in demo_shots):
        doc.add_page_break()
        h = doc.add_heading("Appendix: Live Application Demo Screenshots & Video", level=1)
        for r in h.runs:
            r.font.color.rgb = RGBColor(11, 16, 32)
            r.font.size = Pt(16)
        p_note = doc.add_paragraph()
        p_note.paragraph_format.space_after = Pt(8)
        add_formatted_runs(
            p_note,
            "The walkthrough demo video is saved locally at `docs/assets/signova_demo.mp4` "
            "(excluded from Git per repository binary hygiene policy). Below are the live captures from `http://127.0.0.1:8000/app/`:",
            base_size=10,
        )
        for img_path, caption in demo_shots:
            if not img_path.is_file():
                continue
            p_img = doc.add_paragraph()
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_img.paragraph_format.space_before = Pt(6)
            p_img.add_run().add_picture(str(img_path), width=Inches(6.2))
            p_cap = doc.add_paragraph()
            p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_cap.paragraph_format.space_after = Pt(10)
            add_formatted_runs(
                p_cap, f"**{caption}**", base_size=9, base_color=RGBColor(71, 85, 105)
            )

    doc.save(str(DOCX_PATH))
    return DOCX_PATH


if __name__ == "__main__":
    out = build_docx()
    print(f"Generated: {out}")
