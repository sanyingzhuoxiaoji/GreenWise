#!/usr/bin/env python3
"""Build the editable GreenWise course report from delivery/report.json.

Layout conventions:
- A4, symmetric 2.54 cm margins.
- Headings in SimHei (黑体), body text in SimSun (宋体), all text black.
- Body text justified with a two-character first-line indent.
- Images keep their original colors, centered, with captions below.
- Tables use thin black solid borders and rows that cannot split across pages.
- Footer contains only a centered PAGE field.
- Every manifest page starts on a new Word page via a manual page break.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

A4_WIDTH_CM = 21.0
A4_HEIGHT_CM = 29.7
MARGIN_CM = 2.54
CONTENT_WIDTH_CM = A4_WIDTH_CM - 2 * MARGIN_CM

BODY_FONT = "宋体"
HEADING_FONT = "黑体"
BLACK = RGBColor(0, 0, 0)

STYLE_TITLE = "报告标题"
STYLE_SUBTITLE = "报告副标题"
STYLE_BODY = "报告正文"
STYLE_CAPTION = "题注"
STYLE_TABLE = "表格文字"


def _clean_rpr(rPr, font_name: str) -> None:
    rFonts = rPr.get_or_add_rFonts()
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        key = qn(attr)
        if key in rFonts.attrib:
            del rFonts.attrib[key]
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rFonts.set(qn(attr), font_name)

    color = rPr.get_or_add_color()
    for attr in ("w:themeColor", "w:themeShade", "w:themeTint"):
        key = qn(attr)
        if key in color.attrib:
            del color.attrib[key]
    color.set(qn("w:val"), "000000")


def set_run_font(run, font_name: str, size_pt: float, bold: bool = False) -> None:
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.italic = False
    run.font.color.rgb = BLACK
    _clean_rpr(run._element.get_or_add_rPr(), font_name)


def configure_style(
    style,
    font_name: str,
    size_pt: float,
    bold: bool,
    alignment,
    space_before_pt: float,
    space_after_pt: float,
    line_spacing: float,
    keep_with_next: bool = False,
    first_line_chars: int = 0,
) -> None:
    style.font.name = font_name
    style.font.size = Pt(size_pt)
    style.font.bold = bold
    style.font.italic = False
    style.font.color.rgb = BLACK
    _clean_rpr(style.element.get_or_add_rPr(), font_name)

    pf = style.paragraph_format
    pf.alignment = alignment
    pf.space_before = Pt(space_before_pt)
    pf.space_after = Pt(space_after_pt)
    pf.line_spacing = line_spacing
    pf.keep_with_next = keep_with_next
    if first_line_chars:
        pf.first_line_indent = Pt(size_pt * first_line_chars / 100.0)
        ind = style.element.get_or_add_pPr().get_or_add_ind()
        ind.set(qn("w:firstLineChars"), str(first_line_chars))


def setup_document() -> Document:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(A4_WIDTH_CM)
    section.page_height = Cm(A4_HEIGHT_CM)
    section.top_margin = Cm(MARGIN_CM)
    section.bottom_margin = Cm(MARGIN_CM)
    section.left_margin = Cm(MARGIN_CM)
    section.right_margin = Cm(MARGIN_CM)

    styles = doc.styles
    normal = styles["Normal"]
    configure_style(
        normal,
        BODY_FONT,
        12,
        False,
        WD_ALIGN_PARAGRAPH.LEFT,
        0,
        0,
        1.5,
    )

    title_style = styles.add_style(STYLE_TITLE, WD_STYLE_TYPE.PARAGRAPH)
    title_style.base_style = normal
    configure_style(
        title_style,
        HEADING_FONT,
        22,
        False,
        WD_ALIGN_PARAGRAPH.CENTER,
        0,
        6,
        1.15,
        keep_with_next=True,
    )

    subtitle_style = styles.add_style(STYLE_SUBTITLE, WD_STYLE_TYPE.PARAGRAPH)
    subtitle_style.base_style = normal
    configure_style(
        subtitle_style,
        HEADING_FONT,
        14,
        False,
        WD_ALIGN_PARAGRAPH.CENTER,
        0,
        18,
        1.15,
        keep_with_next=True,
    )

    body_style = styles.add_style(STYLE_BODY, WD_STYLE_TYPE.PARAGRAPH)
    body_style.base_style = normal
    configure_style(
        body_style,
        BODY_FONT,
        12,
        False,
        WD_ALIGN_PARAGRAPH.JUSTIFY,
        0,
        0,
        1.5,
        first_line_chars=200,
    )

    caption_style = styles.add_style(STYLE_CAPTION, WD_STYLE_TYPE.PARAGRAPH)
    caption_style.base_style = normal
    configure_style(
        caption_style,
        BODY_FONT,
        10.5,
        False,
        WD_ALIGN_PARAGRAPH.CENTER,
        3,
        6,
        1.0,
    )

    table_style = styles.add_style(STYLE_TABLE, WD_STYLE_TYPE.PARAGRAPH)
    table_style.base_style = normal
    configure_style(
        table_style,
        BODY_FONT,
        10.5,
        False,
        WD_ALIGN_PARAGRAPH.CENTER,
        0,
        0,
        1.0,
    )

    heading1 = styles["Heading 1"]
    configure_style(
        heading1,
        HEADING_FONT,
        16,
        False,
        WD_ALIGN_PARAGRAPH.LEFT,
        6,
        12,
        1.2,
        keep_with_next=True,
    )

    heading2 = styles["Heading 2"]
    configure_style(
        heading2,
        HEADING_FONT,
        14,
        False,
        WD_ALIGN_PARAGRAPH.LEFT,
        12,
        6,
        1.2,
        keep_with_next=True,
    )

    configure_footer(section)
    return doc


def configure_footer(section) -> None:
    section.footer.is_linked_to_previous = False
    footer = section.footer
    paragraph = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()

    for child in list(paragraph._p):
        if child.tag != qn("w:pPr"):
            paragraph._p.remove(child)

    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.line_spacing = 1.0

    def add_field_run(*, fld_type=None, instr=None, text=None) -> None:
        run = paragraph.add_run()
        set_run_font(run, BODY_FONT, 10.5, False)
        if fld_type is not None:
            element = OxmlElement("w:fldChar")
            element.set(qn("w:fldCharType"), fld_type)
        elif instr is not None:
            element = OxmlElement("w:instrText")
            element.set(qn("xml:space"), "preserve")
            element.text = instr
        else:
            element = OxmlElement("w:t")
            element.text = text or ""
        run._r.append(element)

    add_field_run(fld_type="begin")
    add_field_run(instr=" PAGE ")
    add_field_run(fld_type="separate")
    add_field_run(text="1")
    add_field_run(fld_type="end")


def add_body_paragraph(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph(style=STYLE_BODY)
    run = paragraph.add_run(text)
    set_run_font(run, BODY_FONT, 12, False)


def add_heading(doc: Document, text: str, level: int):
    style_name = "Heading 2" if level == 2 else "Heading 1"
    size_pt = 14 if level == 2 else 16
    paragraph = doc.add_paragraph(style=style_name)
    run = paragraph.add_run(text)
    set_run_font(run, HEADING_FONT, size_pt, False)
    return paragraph


def add_caption(doc: Document, text: str, keep_with_next: bool) -> None:
    paragraph = doc.add_paragraph(style=STYLE_CAPTION)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.keep_with_next = keep_with_next
    run = paragraph.add_run(text)
    set_run_font(run, BODY_FONT, 10.5, False)


def add_image_block(doc: Document, block: dict) -> None:
    image_path: Path = block["path"]
    caption: str = block["caption"]
    width_cm: float = block["width"]

    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.line_spacing = 1.0
    paragraph.paragraph_format.first_line_indent = Pt(0)
    paragraph.paragraph_format.keep_with_next = bool(caption)
    run = paragraph.add_run()
    try:
        run.add_picture(str(image_path), width=Cm(width_cm))
    except Exception as exc:  # noqa: BLE001 - include the offending path
        raise ValueError(f"无法插入图片 {image_path}：{exc}") from exc

    if caption:
        add_caption(doc, caption, keep_with_next=False)


def set_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    existing = tblPr.find(qn("w:tblBorders"))
    if existing is not None:
        tblPr.remove(existing)

    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "4")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), "000000")
        borders.append(element)

    tblPr.insert_element_before(
        borders,
        "w:shd",
        "w:tblLayout",
        "w:tblCellMar",
        "w:tblLook",
        "w:tblCaption",
        "w:tblDescription",
    )


def set_table_width_percent(table) -> None:
    tblPr = table._tbl.tblPr
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = OxmlElement("w:tblW")
        tblPr.insert_element_before(
            tblW,
            "w:jc",
            "w:tblCellSpacing",
            "w:tblInd",
            "w:tblBorders",
            "w:shd",
            "w:tblLayout",
            "w:tblCellMar",
            "w:tblLook",
        )
    tblW.set(qn("w:type"), "pct")
    tblW.set(qn("w:w"), "5000")


def add_table_block(doc: Document, block: dict) -> None:
    rows: list[list] = block["rows"]
    caption: str = block["caption"]

    if caption:
        add_caption(doc, caption, keep_with_next=True)

    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    set_table_width_percent(table)
    set_table_borders(table)

    for row_index, row_data in enumerate(rows):
        row = table.rows[row_index]
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if row_index == 0:
            trPr.append(OxmlElement("w:tblHeader"))

        for col_index, value in enumerate(row_data):
            cell = row.cells[col_index]
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            paragraph = cell.paragraphs[0]
            paragraph.style = STYLE_TABLE
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.space_before = Pt(0)
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.line_spacing = 1.0
            paragraph.paragraph_format.first_line_indent = Pt(0)
            run = paragraph.add_run("" if value is None else str(value))
            set_run_font(run, BODY_FONT, 10.5, bold=(row_index == 0))


def resolve_project_path(project_root: Path, relative_path: str, where: str) -> Path:
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ValueError(f"{where} 的 image 必须是非空字符串")
    path = Path(relative_path)
    if path.is_absolute():
        raise ValueError(f"{where} 的 image 必须是相对项目根目录的路径")
    root_resolved = project_root.resolve()
    resolved = (root_resolved / path).resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"{where} 的 image 超出项目目录：{relative_path}") from exc
    if not resolved.is_file():
        raise FileNotFoundError(f"{where} 的图片不存在：{resolved}")
    return resolved


def load_manifest(project_root: Path, manifest_path: Path) -> dict:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"找不到报告清单：{manifest_path}")
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"报告清单不是合法 JSON：{exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("delivery/report.json 顶层必须是对象")

    title = raw.get("title")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("report.json 的 title 必须是非空字符串")
    subtitle = raw.get("subtitle", "")
    if not isinstance(subtitle, str):
        raise ValueError("report.json 的 subtitle 必须是字符串")

    pages_raw = raw.get("pages")
    if not isinstance(pages_raw, list) or not pages_raw:
        raise ValueError("report.json 的 pages 必须是非空数组")
    if len(pages_raw) > 15:
        raise ValueError(f"页数 {len(pages_raw)} 超过上限 15 页")
    if not 7 <= len(pages_raw) <= 10:
        print(
            f"提示：清单共 {len(pages_raw)} 页，建议为 7-10 页（上限 15 页）。",
            file=sys.stderr,
        )

    pages: list[dict] = []
    for page_index, page_raw in enumerate(pages_raw, start=1):
        page_where = f"第 {page_index} 页"
        if not isinstance(page_raw, dict):
            raise ValueError(f"{page_where} 必须是对象")
        page_title = page_raw.get("title")
        if not isinstance(page_title, str) or not page_title.strip():
            raise ValueError(f"{page_where} 的 title 必须是非空字符串")
        blocks_raw = page_raw.get("blocks")
        if not isinstance(blocks_raw, list):
            raise ValueError(f"{page_where} 的 blocks 必须是数组")

        blocks: list[dict] = []
        for block_index, block_raw in enumerate(blocks_raw, start=1):
            where = f"{page_where}第 {block_index} 个 block"
            if not isinstance(block_raw, dict):
                raise ValueError(f"{where} 必须是对象")
            kinds = [key for key in ("text", "heading", "image", "rows") if key in block_raw]
            if len(kinds) != 1:
                raise ValueError(
                    f"{where} 必须且只能包含 text/heading/image/rows 之一"
                )
            kind = kinds[0]

            if kind in ("text", "heading"):
                value = block_raw[kind]
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{where} 的 {kind} 必须是非空字符串")
                blocks.append({"kind": kind, "text": value})
            elif kind == "image":
                image_path = resolve_project_path(
                    project_root, block_raw.get("image"), where
                )
                caption = block_raw.get("caption", "")
                if not isinstance(caption, str):
                    raise ValueError(f"{where} 的 caption 必须是字符串")
                width = block_raw.get("width", 14)
                if (
                    isinstance(width, bool)
                    or not isinstance(width, (int, float))
                    or not math.isfinite(width)
                    or width <= 0
                ):
                    raise ValueError(f"{where} 的 width 必须是大于 0 的数字（厘米）")
                blocks.append(
                    {
                        "kind": "image",
                        "path": image_path,
                        "caption": caption,
                        "width": min(float(width), CONTENT_WIDTH_CM),
                    }
                )
            else:
                rows = block_raw.get("rows")
                if not isinstance(rows, list) or not rows:
                    raise ValueError(f"{where} 的 rows 必须是非空二维数组")
                if not all(isinstance(row, list) for row in rows):
                    raise ValueError(f"{where} 的 rows 每一项必须是数组")
                col_count = len(rows[0])
                if col_count == 0:
                    raise ValueError(f"{where} 的 rows 不能包含空行")
                if any(len(row) != col_count for row in rows):
                    raise ValueError(f"{where} 的 rows 每行列数必须一致")
                caption = block_raw.get("caption", "")
                if not isinstance(caption, str):
                    raise ValueError(f"{where} 的 caption 必须是字符串")
                blocks.append({"kind": "table", "rows": rows, "caption": caption})

        pages.append({"title": page_title, "blocks": blocks})

    return {"title": title, "subtitle": subtitle, "pages": pages}


def build_document(spec: dict) -> Document:
    doc = setup_document()
    doc.core_properties.title = spec["title"]

    title_paragraph = doc.add_paragraph(style=STYLE_TITLE)
    title_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_run = title_paragraph.add_run(spec["title"])
    set_run_font(title_run, HEADING_FONT, 22, False)

    if spec["subtitle"].strip():
        subtitle_paragraph = doc.add_paragraph(style=STYLE_SUBTITLE)
        subtitle_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        subtitle_run = subtitle_paragraph.add_run(spec["subtitle"])
        set_run_font(subtitle_run, HEADING_FONT, 14, False)

    for page_index, page in enumerate(spec["pages"]):
        heading = add_heading(doc, page["title"], level=1)
        if page_index > 0:
            heading.paragraph_format.page_break_before = True

        for block in page["blocks"]:
            kind = block["kind"]
            if kind == "text":
                add_body_paragraph(doc, block["text"])
            elif kind == "heading":
                add_heading(doc, block["text"], level=2)
            elif kind == "image":
                add_image_block(doc, block)
            elif kind == "table":
                add_table_block(doc, block)

    return doc


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    cache_dir = project_root / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    for key in ("TMP", "TEMP", "TMPDIR"):
        os.environ[key] = str(cache_dir)

    manifest_path = project_root / "delivery" / "report.json"
    output_path = project_root / "delivery" / "GreenWise项目报告.docx"

    try:
        spec = load_manifest(project_root, manifest_path)
        doc = build_document(spec)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        doc.save(str(output_path))
    except Exception as exc:  # noqa: BLE001 - surface a concise message to the user
        print(f"生成失败：{exc}", file=sys.stderr)
        return 1

    print(f"已生成：{output_path}")
    print(f"页数：{len(spec['pages'])}（每页手动分页）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
