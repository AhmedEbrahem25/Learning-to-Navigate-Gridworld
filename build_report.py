"""Build REPORT.pdf from REPORT.md with ReportLab.

Usage:  python -m pip install "reportlab>=4,<5"
        python build_report.py

Handles the Markdown subset used in REPORT.md: headings, paragraphs with
**bold** and `code`, bullet lists, fenced text blocks, $$...$$ equations
(rendered with Matplotlib mathtext), pipe tables and images with captions.
Windows fonts (Calibri, Cambria, Consolas) are used when present; otherwise
the built-in PDF fonts are used.
"""
import re
from io import BytesIO
from pathlib import Path
from urllib.parse import unquote
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem,
                                CondPageBreak, Paragraph, Preformatted, SimpleDocTemplate,
                                Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parent
SOURCE, TARGET = ROOT / "REPORT.md", ROOT / "REPORT.pdf"
TEAL, INK, MUTED = colors.HexColor("#17665F"), colors.HexColor("#1F3A4A"), colors.HexColor("#5B6B70")
ROW_SHADE, RULE = colors.HexColor("#EEF3F2"), colors.HexColor("#B9C7C5")
FOOTER_TITLE = "Learning to Navigate Gridworld"


def register_fonts():
    """Prefer Calibri/Cambria/Consolas; fall back to the standard 14 fonts."""
    folder = Path("C:/Windows/Fonts")
    wanted = {"Body": "calibri.ttf", "Body-Bold": "calibrib.ttf", "Body-Italic": "calibrii.ttf",
              "Body-BoldItalic": "calibriz.ttf", "Head": "cambriab.ttf", "Mono": "consola.ttf"}
    if all((folder / f).exists() for f in wanted.values()):
        for name, file in wanted.items():
            pdfmetrics.registerFont(TTFont(name, str(folder / file)))
        pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold",
                                      italic="Body-Italic", boldItalic="Body-BoldItalic")
        return {"body": "Body", "bold": "Body-Bold", "italic": "Body-Italic",
                "head": "Head", "mono": "Mono"}
    return {"body": "Helvetica", "bold": "Helvetica-Bold", "italic": "Helvetica-Oblique",
            "head": "Times-Bold", "mono": "Courier"}


F = register_fonts()
STYLES = {
    "title": ParagraphStyle("title", fontName=F["head"], fontSize=30, leading=36, textColor=INK,
                            spaceAfter=2),
    "subtitle": ParagraphStyle("subtitle", fontName=F["italic"], fontSize=9.5, leading=12,
                               textColor=MUTED, spaceAfter=14),
    "h2": ParagraphStyle("h2", fontName=F["head"], fontSize=21, leading=26, textColor=INK,
                         spaceBefore=4, spaceAfter=10, keepWithNext=1),
    "h3": ParagraphStyle("h3", fontName=F["bold"], fontSize=13, leading=16, textColor=TEAL,
                         spaceBefore=8, spaceAfter=4, keepWithNext=1),
    "body": ParagraphStyle("body", fontName=F["body"], fontSize=10.5, leading=14.5,
                           textColor=colors.HexColor("#1B1B1B"), spaceAfter=7),
    "label": ParagraphStyle("label", fontName=F["body"], fontSize=10.5, leading=14.5,
                            textColor=colors.HexColor("#1B1B1B"), spaceAfter=7, keepWithNext=1),
    "cell": ParagraphStyle("cell", fontName=F["body"], fontSize=9, leading=11.5),
    "head_cell": ParagraphStyle("head_cell", fontName=F["bold"], fontSize=9, leading=11.5,
                                textColor=colors.white),
    "caption": ParagraphStyle("caption", fontName=F["italic"], fontSize=9, leading=11.5,
                              textColor=colors.HexColor("#333333"), spaceAfter=9),
    "code": ParagraphStyle("code", fontName=F["mono"], fontSize=9, leading=12.5, leftIndent=12,
                           spaceBefore=2, spaceAfter=8),
}


def inline(text):
    """Convert **bold**, `code` and [text](link) to ReportLab paragraph markup."""
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    parts = re.split(r"(`[^`]+`)", text)
    out = []
    for part in parts:
        if part.startswith("`") and part.endswith("`") and len(part) > 1:
            out.append(f'<font name="{F["mono"]}" size="8.5">{escape(part[1:-1])}</font>')
        else:
            out.append(re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(part)))
    return "".join(out)


def equation(tex):
    """Render a display equation to an image with Matplotlib mathtext."""
    tex = tex.replace(r"\mathbf{1}", r"\mathbf{1}").replace(r"\,", r"\ ")
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${tex}$", fontsize=13, color="#17665F")
    buffer = BytesIO()
    fig.savefig(buffer, dpi=220, format="png", bbox_inches="tight", pad_inches=0.04,
                transparent=True)
    plt.close(fig)
    buffer.seek(0)
    width, height = ImageReader(buffer).getSize()
    buffer.seek(0)
    image = Image(buffer, width=width * 72 / 220, height=height * 72 / 220)
    image.hAlign = "LEFT"
    return [image, Spacer(1, 6)]


def table(lines, width):
    rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in lines]
    align = ["RIGHT" if c.strip().endswith(":") else "LEFT" for c in rows[1]]
    rows = [rows[0]] + rows[2:]
    # Column widths proportional to content length, within sensible bounds.
    longest = [max(min(len(r[i]), 60) for r in rows) + 4 for i in range(len(rows[0]))]
    widths = [width * n / sum(longest) for n in longest]
    data = []
    for index, row in enumerate(rows):
        style = STYLES["head_cell"] if index == 0 else STYLES["cell"]
        data.append([Paragraph(inline(c), style) for c in row])
    t = Table(data, colWidths=widths, repeatRows=1)
    commands = [("BACKGROUND", (0, 0), (-1, 0), TEAL),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LINEBELOW", (0, -1), (-1, -1), 0.6, RULE),
                ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6)]
    commands += [("BACKGROUND", (0, r), (-1, r), ROW_SHADE) for r in range(1, len(data), 2)]
    commands += [("ALIGN", (i, 0), (i, -1), a) for i, a in enumerate(align)]
    t.setStyle(TableStyle(commands))
    return [t, Spacer(1, 10)]


def figure(caption, path, width):
    file = ROOT / unquote(path)
    w, h = ImageReader(str(file)).getSize()
    scale = min(width * 0.85 / w, 72 * mm / h)
    image = Image(str(file), width=w * scale, height=h * scale)
    image.hAlign = "CENTER"
    return [KeepTogether([image, Spacer(1, 3), Paragraph(inline(caption), STYLES["caption"])])]


def blocks(markdown):
    """Split the document into Markdown blocks, keeping fenced code intact."""
    lines, current, fenced = markdown.splitlines(), [], False
    for line in lines:
        if line.startswith("```"):
            current.append(line)
            if fenced:
                yield current
                current = []
            fenced = not fenced
        elif fenced or line.strip():
            current.append(line)
        elif current:
            yield current
            current = []
    if current:
        yield current


def story(width):
    flow, seen_section, after_title = [], False, False
    for block in blocks(SOURCE.read_text(encoding="utf-8-sig")):
        first = block[0]
        if first.startswith("# "):
            flow.append(Paragraph(inline(first[2:]), STYLES["title"]))
            after_title = True
            continue
        if after_title:
            flow.append(Paragraph(inline(" ".join(block)), STYLES["subtitle"]))
            after_title = False
            continue
        if first.startswith("## "):
            if seen_section:
                # New section on a new page only when little room is left.
                flow.append(CondPageBreak(70 * mm))
            seen_section = True
            flow.append(Paragraph(inline(first[3:]), STYLES["h2"]))
        elif first.startswith("### "):
            flow.append(Paragraph(inline(first[4:]), STYLES["h3"]))
        elif first.startswith("```"):
            flow.append(Preformatted("\n".join(block[1:-1]), STYLES["code"]))
        elif first.startswith("$$"):
            flow += equation(" ".join(block).strip("$ "))
        elif first.startswith("|"):
            flow += table(block, width)
        elif first.startswith("!["):
            caption, path = re.match(r"!\[(.*)\]\((.*)\)", first).groups()
            group = figure(caption, path, width)[0]._content
            # A heading directly above a figure moves to the next page with it.
            while flow and getattr(flow[-1], "style", None) in (STYLES["h2"], STYLES["h3"]):
                group.insert(0, flow.pop())
            flow.append(KeepTogether(group))
        elif first.startswith("- "):
            items = [ListItem(Paragraph(inline(line[2:]), STYLES["body"]), leftIndent=14)
                     for line in block]
            flow.append(ListFlowable(items, bulletType="bullet", start="•", leftIndent=14,
                                     bulletFontName=F["body"]))
        else:
            text = " ".join(block)
            # Keep table titles and figure labels on the same page as what they describe.
            style = STYLES["label"] if re.match(r"\*\*(Table|Figure) \d", text) else STYLES["body"]
            flow.append(Paragraph(inline(text), style))
    return flow


def decorate(canvas, doc):
    """Running header and footer on every page."""
    width, height = A4
    canvas.saveState()
    canvas.setFont(F["bold"], 8)
    canvas.setFillColor(TEAL)
    canvas.drawString(doc.leftMargin, height - 15 * mm, "FACULTY OF COMPUTER SCIENCE & ENGINEERING")
    canvas.drawRightString(width - doc.rightMargin, height - 15 * mm, "AIE322  /  FALL 2026")
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.6)
    canvas.line(doc.leftMargin, height - 17 * mm, width - doc.rightMargin, height - 17 * mm)
    canvas.line(doc.leftMargin, 16 * mm, width - doc.rightMargin, 16 * mm)
    canvas.setFont(F["body"], 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(doc.leftMargin, 11 * mm, FOOTER_TITLE)
    canvas.drawRightString(width - doc.rightMargin, 11 * mm, f"{doc.page:02d}")
    canvas.restoreState()


def main():
    doc = SimpleDocTemplate(str(TARGET), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=24 * mm, bottomMargin=22 * mm, title=FOOTER_TITLE,
                            author="AIE322 Group 20")
    doc.build(story(doc.width), onFirstPage=decorate, onLaterPages=decorate)
    print(f"Wrote {TARGET.name}")


if __name__ == "__main__":
    main()
