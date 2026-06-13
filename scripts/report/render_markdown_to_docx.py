from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


def clean_inline_md(text: str) -> str:
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    return text.strip()


def set_run_font(run, ascii_font: str = "Times New Roman", east_asia_font: str = "宋体", size: float = 12, bold: bool = False) -> None:
    run.font.name = ascii_font
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east_asia_font)
    run.font.size = Pt(size)
    run.bold = bold


def set_paragraph_spacing(paragraph, before: float = 0, after: float = 6, line: float = 1.35) -> None:
    fmt = paragraph.paragraph_format
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    fmt.line_spacing = line


def set_list_indent(paragraph, indent_spaces: int) -> None:
    level = max(0, indent_spaces // 2)
    paragraph.paragraph_format.left_indent = Pt(level * 18)


def add_page_number(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("第 ")
    set_run_font(run, size=10)
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    r = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = "1"
    r.append(t)
    fld.append(r)
    p._p.append(fld)
    run2 = p.add_run(" 页")
    set_run_font(run2, size=10)


def set_cell_text(cell, text: str, bold: bool = False, center: bool = False) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    if center:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(clean_inline_md(text))
    set_run_font(run, size=10.2, bold=bold)
    set_paragraph_spacing(p, after=0, line=1.12)


def is_table_line(s: str) -> bool:
    s = s.strip()
    return s.startswith("|") and s.endswith("|") and s.count("|") >= 2


def split_row(s: str) -> list[str]:
    return [c.strip() for c in s.strip().strip("|").split("|")]


def is_separator_row(cells: list[str]) -> bool:
    """Check if a row of cells is a table separator row (e.g. |---|---|)."""
    return all(re.match(r'^:?-+:?$', cell.strip()) is not None for cell in cells if cell.strip())


def add_heading(doc: Document, text: str, level: int) -> None:
    size_map = {1: 18, 2: 15, 3: 13, 4: 12}
    before_map = {1: 10, 2: 10, 3: 8, 4: 6}
    para = doc.add_paragraph()
    run = para.add_run(clean_inline_md(text))
    set_run_font(run, east_asia_font="黑体", size=size_map.get(level, 12), bold=True)
    set_paragraph_spacing(para, before=before_map.get(level, 6), after=4)


def render(md_path: Path, out_path: Path, image_path: Path | None = None) -> None:
    lines = md_path.read_text(encoding="utf-8").splitlines()

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    add_page_number(section)

    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    style.font.size = Pt(12)

    title = clean_inline_md(lines[0].lstrip("#").strip()) if lines else out_path.stem
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(title)
    set_run_font(run, east_asia_font="黑体", size=18, bold=True)
    set_paragraph_spacing(p, after=8)

    if image_path and image_path.exists():
        try:
            doc.add_picture(str(image_path), width=Inches(6.2))
            cap = doc.add_paragraph()
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = cap.add_run("图1  负向情绪视角下的四模态补充对比图")
            set_run_font(r, size=10.5)
            set_paragraph_spacing(cap, after=10)
        except Exception:
            pass

    idx = 1
    while idx < len(lines):
        raw = lines[idx].rstrip()
        stripped = raw.strip()
        if not stripped:
            idx += 1
            continue

        heading_match = re.match(r"^(#{2,4})\s+(.*)$", stripped)
        if heading_match:
            level = len(heading_match.group(1)) - 1
            add_heading(doc, heading_match.group(2), level)
            idx += 1
            continue

        if is_table_line(stripped):
            rows = []
            while idx < len(lines) and is_table_line(lines[idx].strip()):
                rows.append(lines[idx].strip())
                idx += 1
            if len(rows) >= 2 and is_separator_row(split_row(rows[1])):
                header = split_row(rows[0])
                body = [split_row(r) for r in rows[2:]]
                table = doc.add_table(rows=1, cols=len(header))
                table.style = "Table Grid"
                for i, text in enumerate(header):
                    set_cell_text(table.rows[0].cells[i], text, bold=True, center=True)
                for row in body:
                    tr = table.add_row().cells
                    for i in range(len(header)):
                        set_cell_text(tr[i], row[i] if i < len(row) else "")
                doc.add_paragraph()
            continue

        number_match = re.match(r"^(\s*)(\d+)\.\s+(.*)$", raw)
        if number_match:
            p = doc.add_paragraph()
            set_list_indent(p, len(number_match.group(1)))
            run = p.add_run(f"{number_match.group(2)}. {clean_inline_md(number_match.group(3))}")
            set_run_font(run)
            set_paragraph_spacing(p, after=2)
            idx += 1
            continue

        bullet_match = re.match(r"^(\s*)-\s+(.*)$", raw)
        if bullet_match:
            p = doc.add_paragraph(style="List Bullet")
            set_list_indent(p, len(bullet_match.group(1)))
            run = p.add_run(clean_inline_md(bullet_match.group(2)))
            set_run_font(run)
            set_paragraph_spacing(p, after=2)
            idx += 1
            continue

        p = doc.add_paragraph()
        run = p.add_run(clean_inline_md(stripped))
        set_run_font(run)
        set_paragraph_spacing(p, after=4)
        idx += 1

    doc.save(str(out_path))


def main() -> int:
    if len(sys.argv) < 3:
        print("Usage: python render_markdown_to_docx.py <input.md> <output.docx> [image_path]")
        return 1
    md_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    image_path = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    render(md_path, out_path, image_path)
    print(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
