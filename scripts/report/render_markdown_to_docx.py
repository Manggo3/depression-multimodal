from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import RGBColor
from docx.shared import Inches, Pt


def clean_inline_md(text: str) -> str:
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    return text.strip()


def set_run_font(
    run: Any,
    ascii_font: str = "Times New Roman",
    east_asia_font: str = "宋体",
    size: float = 12,
    bold: bool = False,
) -> None:
    run.font.name = ascii_font
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east_asia_font)
    run.font.size = Pt(size)
    run.bold = bold


def set_paragraph_spacing(
    paragraph: Any,
    before: float = 0,
    after: float = 6,
    line: float = 1.35,
) -> None:
    fmt = paragraph.paragraph_format
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    fmt.line_spacing = line


def set_list_indent(paragraph: Any, indent_spaces: int) -> None:
    level = max(0, indent_spaces // 2)
    paragraph.paragraph_format.left_indent = Pt(level * 18)


def add_page_number(section: Any) -> None:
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


def add_table_of_contents(doc: Document) -> None:
    """Insert an updateable Word table-of-contents field."""
    add_heading(doc, "目录", 1)
    paragraph = doc.add_paragraph()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = ' TOC \\o "1-3" \\h \\z \\u '
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    placeholder = OxmlElement("w:t")
    placeholder.text = "目录将在打开文档时自动更新；如未显示，请在Word中选择全部后更新域。"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run = paragraph.add_run()
    run._r.append(begin)
    run._r.append(instruction)
    run._r.append(separate)
    run._r.append(placeholder)
    run._r.append(end)
    set_paragraph_spacing(paragraph, after=6)


def add_inline_runs(
    paragraph: Any,
    text: str,
    *,
    size: float = 12,
    default_bold: bool = False,
    color: RGBColor | None = None,
) -> None:
    """Render a small, safe subset of Markdown inline formatting."""
    token_pattern = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`)")
    for token in token_pattern.split(text):
        if not token:
            continue
        is_bold = token.startswith("**") and token.endswith("**")
        is_code = token.startswith("`") and token.endswith("`")
        content = token[2:-2] if is_bold else token[1:-1] if is_code else token
        run = paragraph.add_run(content)
        set_run_font(
            run,
            ascii_font="Consolas" if is_code else "Times New Roman",
            east_asia_font="微软雅黑" if is_code else "宋体",
            size=size,
            bold=default_bold or is_bold,
        )
        if color is not None:
            run.font.color.rgb = color


def set_cell_text(
    cell: Any,
    text: str,
    *,
    bold: bool = False,
    center: bool = False,
    size: float = 10.2,
) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    if center:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_inline_runs(p, text, size=size, default_bold=bold)
    set_paragraph_spacing(p, after=0, line=1.12)


def is_table_line(s: str) -> bool:
    s = s.strip()
    return s.startswith("|") and s.endswith("|") and s.count("|") >= 2


def split_row(s: str) -> list[str]:
    return [c.strip() for c in s.strip().strip("|").split("|")]


def is_separator_row(cells: list[str]) -> bool:
    """Check if a row of cells is a table separator row (e.g. |---|---|)."""
    return all(re.match(r'^:?-+:?$', cell.strip()) is not None for cell in cells if cell.strip())


def shade_cell(cell: Any, fill: str) -> None:
    """Apply a solid-looking Word cell fill using a clear shading element."""
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), fill)
    tc_pr.append(shading)


def repeat_table_header(row: Any) -> None:
    """Mark a table row to repeat at the top of each Word page."""
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def text_width_score(text: str) -> float:
    """Estimate relative visual width for mixed Chinese and Latin text."""
    cleaned = clean_inline_md(text)
    return sum(1.0 if ord(char) > 127 else 0.55 for char in cleaned)


def compute_column_widths(
    header: list[str], body: list[list[str]], total_width_inches: float
) -> list[float]:
    """Allocate table width using bounded content-aware column weights."""
    weights: list[float] = []
    for index, heading in enumerate(header):
        values = [heading] + [row[index] if index < len(row) else "" for row in body]
        scores = [min(text_width_score(value), 32.0) for value in values]
        weight = max(3.0, 0.55 * max(scores, default=3.0) + 0.45 * (sum(scores) / max(len(scores), 1)))
        nonempty = [clean_inline_md(value) for value in values if clean_inline_md(value)]
        if nonempty and all(re.fullmatch(r"[0-9.±+\-/%（）()]+", value) for value in nonempty[1:]):
            weight = min(weight, 6.5)
        weights.append(weight)
    minimum = 0.55 if len(header) >= 7 else 0.65
    available = max(0.0, total_width_inches - minimum * len(header))
    weight_sum = sum(weights) or 1.0
    return [minimum + available * weight / weight_sum for weight in weights]


def set_table_width(table: Any, width_inches: float, column_widths: list[float]) -> None:
    """Set table, grid, and cell widths explicitly for stable Office rendering."""
    table.autofit = False
    width_twips = int(width_inches * 1440)
    table_width = table._tbl.tblPr.first_child_found_in("w:tblW")
    if table_width is None:
        table_width = OxmlElement("w:tblW")
        table._tbl.tblPr.append(table_width)
    table_width.set(qn("w:w"), str(width_twips))
    table_width.set(qn("w:type"), "dxa")
    grid_columns = table._tbl.tblGrid.gridCol_lst
    for index, width in enumerate(column_widths):
        if index < len(grid_columns):
            grid_columns[index].set(qn("w:w"), str(int(width * 1440)))
    for row in table.rows:
        row_properties = row._tr.get_or_add_trPr()
        cannot_split = OxmlElement("w:cantSplit")
        row_properties.append(cannot_split)
        for index, cell in enumerate(row.cells):
            column_width = Inches(column_widths[min(index, len(column_widths) - 1)])
            cell.width = column_width
            cell_properties = cell._tc.get_or_add_tcPr()
            tc_width = cell_properties.first_child_found_in("w:tcW")
            if tc_width is None:
                tc_width = OxmlElement("w:tcW")
                cell_properties.append(tc_width)
            tc_width.set(qn("w:w"), str(int(column_widths[min(index, len(column_widths) - 1)] * 1440)))
            tc_width.set(qn("w:type"), "dxa")


def add_heading(doc: Document, text: str, level: int) -> None:
    size_map = {1: 18, 2: 15, 3: 13, 4: 12}
    before_map = {1: 10, 2: 10, 3: 8, 4: 6}
    para = doc.add_heading(level=min(level, 4))
    para.clear()
    run = para.add_run(clean_inline_md(text))
    set_run_font(run, east_asia_font="黑体", size=size_map.get(level, 12), bold=True)
    set_paragraph_spacing(para, before=before_map.get(level, 6), after=4)
    para.paragraph_format.keep_with_next = True


def add_image(doc: Document, md_path: Path, alt_text: str, image_ref: str) -> None:
    """Insert an image referenced from Markdown and add a centered caption."""
    image_path = (md_path.parent / image_ref).resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Markdown image not found: {image_path}")
    doc.add_picture(str(image_path), width=Inches(6.15))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption = doc.add_paragraph()
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_inline_runs(caption, alt_text, size=9.5)
    set_paragraph_spacing(caption, after=8, line=1.0)


def render(md_path: Path, out_path: Path, image_path: Path | None = None) -> None:
    lines = md_path.read_text(encoding="utf-8").splitlines()

    doc = Document()
    zoom = doc.settings.element.find(qn("w:zoom"))
    if zoom is not None:
        zoom.set(qn("w:percent"), "100")
    update_fields = OxmlElement("w:updateFields")
    update_fields.set(qn("w:val"), "true")
    doc.settings.element.append(update_fields)
    section = doc.sections[0]
    section.page_width = Inches(8.27)
    section.page_height = Inches(11.69)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.different_first_page_header_footer = True
    add_page_number(section)

    first_header = section.first_page_header
    first_header.paragraphs[0].text = ""
    first_footer = section.first_page_footer
    first_footer.paragraphs[0].text = ""

    header = section.header
    header_p = header.paragraphs[0]
    header_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    header_text = (
        "四模态情绪识别模型测试报告（V4·导师版）"
        if "导师版" in out_path.stem
        else "四模态情绪识别模型测试、选型与优化升级报告（V4）"
    )
    add_inline_runs(
        header_p,
        header_text,
        size=9,
        color=RGBColor(89, 89, 89),
    )

    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    style.font.size = Pt(12)

    title = clean_inline_md(lines[0].lstrip("#").strip()) if lines else out_path.stem
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(title)
    set_run_font(run, east_asia_font="黑体", size=20, bold=True)
    set_paragraph_spacing(p, before=120, after=24, line=1.2)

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
    cover_mode = True
    while idx < len(lines):
        raw = lines[idx].rstrip()
        stripped = raw.strip()
        if not stripped:
            idx += 1
            continue

        if stripped == "---PAGEBREAK---":
            doc.add_page_break()
            cover_mode = False
            idx += 1
            continue

        if stripped == "---TOC---":
            add_table_of_contents(doc)
            idx += 1
            continue

        if stripped == "---":
            idx += 1
            continue

        image_match = re.match(r"^!\[(.*?)\]\((.*?)\)$", stripped)
        if image_match:
            add_image(doc, md_path, image_match.group(1), image_match.group(2))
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
                repeat_table_header(table.rows[0])
                font_size = 7.4 if len(header) >= 7 else 8.2 if len(header) >= 6 else 9.0 if len(header) >= 5 else 9.7
                for i, text in enumerate(header):
                    shade_cell(table.rows[0].cells[i], "D9EAF7")
                    set_cell_text(
                        table.rows[0].cells[i],
                        text,
                        bold=True,
                        center=True,
                        size=font_size,
                    )
                for row in body:
                    tr = table.add_row().cells
                    for i in range(len(header)):
                        set_cell_text(
                            tr[i],
                            row[i] if i < len(row) else "",
                            size=font_size,
                        )
                column_widths = compute_column_widths(header, body, 6.27)
                set_table_width(table, 6.27, column_widths)
                doc.add_paragraph()
            continue

        number_match = re.match(r"^(\s*)(\d+)\.\s+(.*)$", raw)
        if number_match:
            p = doc.add_paragraph()
            set_list_indent(p, len(number_match.group(1)))
            add_inline_runs(
                p,
                f"{number_match.group(2)}. {number_match.group(3)}",
            )
            set_paragraph_spacing(p, after=2)
            idx += 1
            continue

        bullet_match = re.match(r"^(\s*)-\s+(.*)$", raw)
        if bullet_match:
            p = doc.add_paragraph(style="List Bullet")
            set_list_indent(p, len(bullet_match.group(1)))
            add_inline_runs(p, bullet_match.group(2))
            set_paragraph_spacing(p, after=2)
            idx += 1
            continue

        p = doc.add_paragraph()
        is_source = stripped.startswith("来源：") or stripped.startswith("来源:")
        if cover_mode:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_inline_runs(
            p,
            stripped,
            size=9.5 if is_source else 12.5 if cover_mode else 12,
            color=RGBColor(89, 89, 89) if is_source else None,
        )
        set_paragraph_spacing(p, after=9 if cover_mode else 4)
        idx += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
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
