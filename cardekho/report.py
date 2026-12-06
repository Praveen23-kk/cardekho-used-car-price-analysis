"""Render the CarDekho Markdown report to a print-ready A4 PDF."""

import re
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

from matplotlib import get_data_path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm, mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
INK = colors.HexColor("#182D36")
DIM = colors.HexColor("#41616A")
ACCENT = colors.HexColor("#136A63")
RULE = colors.HexColor("#C8DAD7")
PAGE_WIDTH, PAGE_HEIGHT = A4
TEXT_WIDTH = PAGE_WIDTH - 36 * mm - 12


def register_fonts():
    fonts = Path(get_data_path()) / "fonts" / "ttf"
    for name, source in [
        ("Report", "DejaVuSans"), ("ReportBold", "DejaVuSans-Bold"),
        ("ReportItalic", "DejaVuSans-Oblique"),
        ("ReportBoldItalic", "DejaVuSans-BoldOblique"),
    ]:
        pdfmetrics.registerFont(TTFont(name, str(fonts / f"{source}.ttf")))
    pdfmetrics.registerFontFamily("Report", normal="Report", bold="ReportBold",
                                  italic="ReportItalic", boldItalic="ReportBoldItalic")


def make_styles():
    body = ParagraphStyle("Body", fontName="Report", fontSize=9.5, leading=14,
                          spaceAfter=6, textColor=INK, allowWidows=0, allowOrphans=0)
    styles = {"body": body}
    for level, size, leading, before, after, color in [
        (1, 24, 29, 0, 10, INK), (2, 15, 19, 8, 5, ACCENT),
        (3, 11, 15, 5, 4, INK),
    ]:
        styles[level] = ParagraphStyle(f"Heading{level}", parent=body, fontName="ReportBold",
            fontSize=size, leading=leading, spaceBefore=before, spaceAfter=after,
            textColor=color, keepWithNext=True)
    styles["list"] = ParagraphStyle("List", parent=body, leftIndent=15, bulletIndent=1,
                                    bulletFontName="Report", bulletFontSize=8)
    styles["cell"] = ParagraphStyle("Cell", parent=body, fontSize=8.2, leading=11,
                                    spaceAfter=0)
    styles["header"] = ParagraphStyle("ColumnHeading", parent=styles["cell"],
                                      fontName="ReportBold", textColor=colors.white)
    return styles


def inline(source):
    source = escape(source)
    source = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", source)
    source = re.sub(r"`([^\x60]+)`", r'<font color="#315562">\1</font>', source)
    source = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", source)

    def link(match):
        name, target = match.groups()
        if target.startswith(("https://", "http://")):
            return f'<a href={quoteattr(target)} color="#136A63">{name}</a>'
        return name

    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, source)


def report_table(lines, styles):
    rows = [[cell.strip() for cell in row.strip("|").split("|")] for row in lines]
    headings = rows[0]
    values = [row for row in rows[1:] if not all(re.fullmatch(r":?-{3,}:?", c) for c in row)]
    if any(len(row) != len(headings) for row in values):
        raise ValueError(f"Inconsistent Markdown table at {lines[0]}")
    # Give label columns extra room and allow long descriptions to wrap.
    weights = []
    for column in zip(headings, *values):
        widths = [pdfmetrics.stringWidth(re.sub(r"[\x60*]", "", item), "Report", 8.2)
                  for item in column]
        weights.append(max(36, min(190, max(widths) + 12)))
    widths = [TEXT_WIDTH * weight / sum(weights) for weight in weights]
    cells = [[Paragraph(inline(c), styles["header"]) for c in headings]]
    cells.extend([Paragraph(inline(c), styles["cell"]) for c in row] for row in values)
    table = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT", spaceBefore=2, spaceAfter=8)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F1F6F5"), colors.white]),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, RULE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return table


def make_story(source, assets):
    styles = make_styles()
    story, pending = [], []

    def flush():
        if pending:
            story.append(Paragraph(inline(" ".join(pending)), styles["body"]))
            pending.clear()

    lines = iter(source.splitlines())
    line = next(lines, None)
    while line is not None:
        line = line.strip()
        heading = re.fullmatch(r"(#{1,3}) +(.+)", line)
        item = re.fullmatch(r"([-*]|\d+[.)]) +(.+)", line)
        picture = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", line)
        if line.startswith("|"):
            flush()
            rows = []
            while line is not None and line.strip().startswith("|"):
                rows.append(line.strip())
                line = next(lines, None)
            story.append(report_table(rows, styles))
            continue
        if not line or line == "<!-- pagebreak -->" or heading or item or picture:
            flush()
            if line == "<!-- pagebreak -->":
                story.append(PageBreak())
            elif heading:
                story.append(Paragraph(inline(heading[2]), styles[len(heading[1])]))
            elif item:
                marker = "•" if item[1] in ("-", "*") else item[1]
                story.append(Paragraph(inline(item[2]), styles["list"], bulletText=marker))
            elif picture:
                path = assets / picture[2]
                width, height = ImageReader(str(path)).getSize()
                scale = min(16 * cm / width, 6.6 * cm / height)
                story.extend([Image(str(path), width=width*scale, height=height*scale),
                              Spacer(0, 5)])
        else:
            pending.append(line)
        line = next(lines, None)
    flush()
    return story


def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(RULE)
    canvas.line(18*mm, 16*mm, PAGE_WIDTH - 18*mm, 16*mm)
    canvas.setFont("Report", 8)
    canvas.setFillColor(DIM)
    canvas.drawString(18*mm, 11*mm, "CarDekho selling-price analysis")
    canvas.drawRightString(PAGE_WIDTH - 18*mm, 11*mm, str(doc.page))
    canvas.restoreState()


def render(source, assets, output):
    register_fonts()
    document = SimpleDocTemplate(output, pagesize=A4,
        leftMargin=18*mm, rightMargin=18*mm, topMargin=15*mm, bottomMargin=21*mm,
        title="CarDekho selling-price analysis", subject="Vehicle age and annual distance")
    document.build(make_story(source, assets), onFirstPage=footer, onLaterPages=footer)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    render((OUTPUT_DIR / "CarDekho_report.md").read_text(encoding="utf-8"),
           OUTPUT_DIR, str(OUTPUT_DIR / "CarDekho_report.pdf"))


if __name__ == "__main__":
    main()
