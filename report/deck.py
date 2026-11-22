from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from lxml import etree
from matplotlib import font_manager
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.presentation import Presentation as PresentationType
from pptx.slide import Slide
from pptx.text.text import TextFrame, _Paragraph
from pptx.util import Emu, Inches, Pt

FONT = "Pretendard"
INK = RGBColor(0x0B, 0x0B, 0x0B)
INK_2 = RGBColor(0x52, 0x51, 0x4E)
MUTED = RGBColor(0x8A, 0x89, 0x84)
ACCENT = RGBColor(0x25, 0x63, 0xEB)
NEGATIVE = RGBColor(0xE3, 0x49, 0x48)
RULE = RGBColor(0xE6, 0xE5, 0xE0)
WIDTH = Inches(13.333)
HEIGHT = Inches(7.5)
MARGIN = Inches(0.6)
TITLE_TOP = Inches(0.45)
BODY_TOP = Inches(1.45)
FOOTER_TOP = Inches(7.05)


@dataclass(frozen=True)
class Run:
    text: str
    bold: bool = False
    color: RGBColor | None = None
    size: float | None = None


Line = str | Sequence[Run]


@dataclass
class Deck:
    footer: str
    prs: PresentationType = field(default_factory=Presentation)
    count: int = 0

    def __post_init__(self) -> None:
        self.prs.slide_width = WIDTH
        self.prs.slide_height = HEIGHT

    def blank(self) -> Slide:
        slide = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        self.count += 1
        result: Slide = slide
        return result

    def content(self, title: str, notes: str = "") -> Slide:
        slide = self.blank()
        add_text(slide, title, MARGIN, TITLE_TOP, WIDTH - 2 * MARGIN, Inches(0.8), size=28, bold=True)
        add_text(slide, self.footer, MARGIN, FOOTER_TOP, Inches(8), Inches(0.3), size=10, color=MUTED)
        add_text(slide, str(self.count), WIDTH - MARGIN - Inches(1), FOOTER_TOP, Inches(1), Inches(0.3), size=10, color=MUTED, align=PP_ALIGN.RIGHT)
        notes_frame = slide.notes_slide.notes_text_frame
        if notes and notes_frame is not None:
            notes_frame.text = notes
        return slide

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.prs.save(str(path))


def _set_font(run_element: etree._Element, size: float, bold: bool, color: RGBColor) -> None:
    rpr = run_element.get_or_add_rPr()
    rpr.set("sz", str(int(size * 100)))
    rpr.set("b", "1" if bold else "0")
    rpr.set("lang", "ko-KR")
    for tag in ("a:solidFill", "a:latin", "a:ea", "a:cs"):
        for old in rpr.findall(qn(tag)):
            rpr.remove(old)
    fill = etree.SubElement(rpr, qn("a:solidFill"))
    clr = etree.SubElement(fill, qn("a:srgbClr"))
    clr.set("val", str(color))
    for tag in ("a:latin", "a:ea", "a:cs"):
        etree.SubElement(rpr, qn(tag)).set("typeface", FONT)


def _fill_paragraph(paragraph: _Paragraph, line: Line, size: float, bold: bool, color: RGBColor) -> None:
    runs = [Run(line)] if isinstance(line, str) else list(line)
    for spec in runs:
        run = paragraph.add_run()
        run.text = spec.text
        _set_font(run._r, spec.size or size, spec.bold or bold, spec.color or color)


def _frame(slide: Slide, left: int, top: int, width: int, height: int) -> TextFrame:
    box = slide.shapes.add_textbox(Emu(int(left)), Emu(int(top)), Emu(int(width)), Emu(int(height)))
    frame: TextFrame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = Emu(0)
    frame.margin_top = frame.margin_bottom = Emu(0)
    frame.vertical_anchor = MSO_ANCHOR.TOP
    return frame


def add_text(
    slide: Slide,
    text: Line,
    left: int,
    top: int,
    width: int,
    height: int,
    size: float = 16,
    bold: bool = False,
    color: RGBColor = INK,
    align: PP_ALIGN = PP_ALIGN.LEFT,
) -> None:
    frame = _frame(slide, left, top, width, height)
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    _fill_paragraph(paragraph, text, size, bold, color)


def add_paragraphs(
    slide: Slide,
    lines: Sequence[Line],
    left: int,
    top: int,
    width: int,
    height: int,
    size: float = 16,
    color: RGBColor = INK,
    bullet: bool = True,
    space_after: float = 9,
    headers: Sequence[int] = (),
) -> None:
    frame = _frame(slide, left, top, width, height)
    for i, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        paragraph.space_after = Pt(space_after)
        if i in headers and i > 0:
            paragraph.space_before = Pt(space_after * 1.5)
        if bullet and i not in headers:
            ppr = paragraph._p.get_or_add_pPr()
            ppr.set("marL", str(Inches(0.25)))
            ppr.set("indent", str(-Inches(0.25)))
            char = etree.SubElement(ppr, qn("a:buChar"))
            char.set("char", "•")
        _fill_paragraph(paragraph, line, size, False, color)


def add_image(slide: Slide, path: Path, left: int, top: int, max_width: int, max_height: int, align: str = "center") -> tuple[int, int, int, int]:
    with Image.open(path) as image:
        w_px, h_px = image.size
    scale = min(max_width / w_px, max_height / h_px)
    width, height = int(w_px * scale), int(h_px * scale)
    x = left + (max_width - width) // 2 if align == "center" else left
    pic = slide.shapes.add_picture(str(path), Emu(int(x)), Emu(int(top)), Emu(width), Emu(height))
    pic.name = path.stem
    return int(x), top, width, height


def add_table(
    slide: Slide,
    rows: Sequence[Sequence[str]],
    left: int,
    top: int,
    width: int,
    col_widths: Sequence[float],
    size: float = 12,
    row_height: float = 0.36,
    highlight_rows: Sequence[int] = (),
    bold_cells: Sequence[tuple[int, int]] = (),
) -> None:
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Emu(int(left)), Emu(int(top)), Emu(int(width)), Inches(row_height * len(rows)))
    table = shape.table
    tbl = shape._element.graphic.graphicData.tbl
    assert tbl is not None and tbl.tblPr is not None
    tbl_pr = tbl.tblPr
    for attr in ("firstRow", "bandRow"):
        tbl_pr.set(attr, "0")
    style = tbl_pr.find(qn("a:tableStyleId"))
    if style is not None:
        style.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"
    total = sum(col_widths)
    for j, w in enumerate(col_widths):
        table.columns[j].width = Emu(int(width * w / total))
    for i, row in enumerate(rows):
        table.rows[i].height = Inches(row_height)
        for j, value in enumerate(row):
            cell = table.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            frame = cell.text_frame
            frame.word_wrap = True
            paragraph = frame.paragraphs[0]
            paragraph.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            emphasized = (i, j) in bold_cells
            color = ACCENT if i in highlight_rows or emphasized else INK
            _fill_paragraph(paragraph, value, size, i == 0 or emphasized, color)
            cell.fill.background()


def export_pdf(pptx: Path) -> Path:
    fonts = [Path(f) for f in font_manager.findSystemFonts() if Path(f).name.startswith(FONT)]
    if not fonts:
        raise FileNotFoundError(f"{FONT} font files not found; install {FONT} to export the PDF")
    with tempfile.TemporaryDirectory() as tmp:
        font_dir = Path(tmp) / "profile" / "user" / "fonts"
        font_dir.mkdir(parents=True)
        for font in fonts:
            shutil.copy(font, font_dir / font.name)
        subprocess.run(
            ["soffice", f"-env:UserInstallation=file://{tmp}/profile", "--headless", "--convert-to", "pdf", "--outdir", str(pptx.parent), str(pptx)],
            check=True,
            capture_output=True,
            timeout=600,
        )
    return pptx.with_suffix(".pdf")
