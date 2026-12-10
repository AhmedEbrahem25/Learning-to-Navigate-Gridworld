"""Build REPORT.pdf from REPORT.md with ReportLab.

Usage:  python -m pip install "reportlab>=4,<5"
        python build_report.py

The script draws the map figure (results/map.png) from environment.MAP, then
lays out a cover page, a table of contents and the report body. It handles
the Markdown subset used in REPORT.md: headings, paragraphs with **bold** and
`code`, bullet lists, fenced text blocks, $$...$$ equations (rendered with
Matplotlib mathtext), pipe tables and images with captions. Windows fonts
(Calibri, Cambria, Consolas) are used when present; otherwise the built-in
PDF fonts are used.
"""
import csv
import re
from io import BytesIO
from pathlib import Path
from urllib.parse import unquote
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, Image, KeepTogether,
                                ListFlowable, ListItem, NextPageTemplate, PageBreak,
                                PageTemplate, Paragraph, Preformatted, Spacer, Table,
                                TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

from environment import MAP

ROOT = Path(__file__).resolve().parent
SOURCE, TARGET = ROOT / "REPORT.md", ROOT / "REPORT.pdf"
RESULTS = ROOT / "results"

# Palette: one accent (teal) plus ink, muted text and quiet fills.
TEAL = colors.HexColor("#17665F")
TEAL_DARK = colors.HexColor("#0F4A45")
TEAL_TINT = colors.HexColor("#E7F1EF")
INK = colors.HexColor("#1F3A4A")
TEXT = colors.HexColor("#1B1B1B")
MUTED = colors.HexColor("#5B6B70")
ROW_SHADE = colors.HexColor("#F3F7F6")
RULE = colors.HexColor("#C9D6D4")

TITLE = "Learning to Navigate Gridworld"
SUBTITLE = ("Dynamic programming, temporal-difference learning and policy gradients "
            "on one small game, tested on rules they never saw")
COURSE = "AIE322 Advanced Machine Learning"
DATE = "December 2026"
REPO = "github.com/AhmedEbrahem25/Learning-to-Navigate-Gridworld"
TEAM = [("Kareem Mahmoud Shehatah Mohamed Ali Awad", "23101440"),
        ("Ahmed Ebrahem Hamdy Abdelzaher Algharib", "23102354"),
        ("Mahmoud Emad Mohamed Mohamed Awad", "23101474"),
        ("Mohamed Soliman Mohamed Abdelhamid Habib", "23101462")]


# ---------------------------------------------------------------------------
# Fonts and styles
# ---------------------------------------------------------------------------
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


def style(name, **kw):
    base = dict(fontName=F["body"], fontSize=10.5, leading=15, textColor=TEXT)
    base.update(kw)
    return ParagraphStyle(name, **base)


STYLES = {
    "h2": style("h2", fontName=F["head"], fontSize=20, leading=25, textColor=INK,
                spaceBefore=6, spaceAfter=4, keepWithNext=1),
    "h3": style("h3", fontName=F["bold"], fontSize=12.5, leading=16, textColor=TEAL,
                spaceBefore=10, spaceAfter=3, keepWithNext=1),
    "body": style("body", spaceAfter=7),
    "label": style("label", spaceAfter=6, keepWithNext=1),
    "callout": style("callout"),
    "cell": style("cell", fontSize=9, leading=11.5),
    "head_cell": style("head_cell", fontName=F["bold"], fontSize=9, leading=11.5,
                       textColor=colors.white),
    "caption": style("caption", fontSize=9, leading=12, textColor=MUTED, spaceAfter=10),
    "code": style("code", fontName=F["mono"], fontSize=8.8, leading=12.5),
    "toc0": style("toc0", fontSize=11.5, leading=21, textColor=INK),
    "eyebrow": style("eyebrow", fontName=F["bold"], fontSize=8.5, leading=11, textColor=TEAL,
                     spaceAfter=6),
}


def inline(text):
    """Convert **bold**, `code` and [text](link) to ReportLab paragraph markup."""
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    out = []
    for part in re.split(r"(`[^`]+`)", text):
        if part.startswith("`") and part.endswith("`") and len(part) > 1:
            out.append(f'<font name="{F["mono"]}" size="8.6" color="#0F4A45">'
                       f'{escape(part[1:-1])}</font>')
        else:
            out.append(re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(part)))
    return "".join(out)


def boxed(content, width, fill=TEAL_TINT, bar=TEAL, pad=8):
    """A shaded panel with a coloured left bar, used for callouts, code and equations."""
    t = Table([[content]], colWidths=[width])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), fill),
                           ("LINEBEFORE", (0, 0), (0, -1), 3, bar),
                           ("LEFTPADDING", (0, 0), (-1, -1), pad + 4),
                           ("RIGHTPADDING", (0, 0), (-1, -1), pad),
                           ("TOPPADDING", (0, 0), (-1, -1), pad),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), pad)]))
    return t


class Rule(Spacer):
    """Two-tone underline below a section heading."""

    def __init__(self, width):
        super().__init__(width, 14)            # Includes the gap below the line.
        self.keepWithNext = 1

    def draw(self):
        self.canv.setStrokeColor(TEAL)
        self.canv.setLineWidth(1.4)
        self.canv.line(0, 12, 28 * mm, 12)
        self.canv.setStrokeColor(RULE)
        self.canv.setLineWidth(0.5)
        self.canv.line(28 * mm, 12, self.width, 12)


# ---------------------------------------------------------------------------
# Generated figure: the training map
# ---------------------------------------------------------------------------
def draw_map():
    """Draw results/map.png from environment.MAP, with both eight-move routes."""
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    fills = {"#": "#40525A", "S": "#D1E7EF", "G": "#91D0AB"}
    for r, row in enumerate(MAP):
        for c, tile in enumerate(row):
            ax.add_patch(Rectangle((c, 4 - r), 1, 1, facecolor=fills.get(tile, "white"),
                                   edgecolor="#BAC9CB", linewidth=1.2))
            if tile in "SG":
                ax.text(c + 0.1, 4 - r + 0.9, tile, ha="left", va="top", fontsize=13,
                        fontweight="bold", color="#173A40", zorder=4)
            if tile == "C":
                ax.add_patch(plt.Circle((c + 0.5, 4 - r + 0.5), 0.24, color="#EBA62F", zorder=4))
                ax.text(c + 0.5, 4 - r + 0.5, "C", ha="center", va="center", fontsize=11,
                        fontweight="bold", color="white", zorder=5)
    coin_route = [(0.5, 4.5), (4.5, 4.5), (4.5, 0.5)]
    plain_route = [(0.5, 4.5), (0.5, 0.5), (4.5, 0.5)]
    ax.plot(*zip(*coin_route), color="#17665F", linewidth=3, zorder=3, label="17 points (coin)")
    ax.plot(*zip(*plain_route), color="#98613E", linewidth=2.2, linestyle=(0, (4, 3)),
            zorder=3, label="12 points")
    for i in range(5):
        ax.text(i + 0.5, 5.12, str(i), ha="center", fontsize=9, color="#5B6B70")
        ax.text(-0.15, 4 - i + 0.5, str(i), va="center", ha="right", fontsize=9,
                color="#5B6B70")
    ax.set_xlim(-0.4, 5.05)
    ax.set_ylim(-0.75, 5.4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.04), ncol=2, frameon=False,
              fontsize=9)
    fig.savefig(RESULTS / "map.png", dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Markdown blocks -> flowables
# ---------------------------------------------------------------------------
def equation(tex, width):
    """Render a display equation with Matplotlib mathtext inside a quiet panel."""
    tex = tex.replace(r"\,", r"\ ")
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${tex}$", fontsize=14, color="#0F4A45")
    buffer = BytesIO()
    fig.savefig(buffer, dpi=240, format="png", bbox_inches="tight", pad_inches=0.03,
                transparent=True)
    plt.close(fig)
    buffer.seek(0)
    w, h = ImageReader(buffer).getSize()
    buffer.seek(0)
    image = Image(buffer, width=w * 72 / 240, height=h * 72 / 240)
    image.hAlign = "CENTER"
    return [boxed(image, width, fill=ROW_SHADE, bar=RULE, pad=7), Spacer(1, 8)]


def table(lines, width):
    rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in lines]
    align = ["RIGHT" if c.strip().endswith(":") else "LEFT" for c in rows[1]]
    rows = [rows[0]] + rows[2:]
    # Column widths proportional to content length, within sensible bounds.
    longest = [max(min(len(r[i]), 60) for r in rows) + 4 for i in range(len(rows[0]))]
    widths = [width * n / sum(longest) for n in longest]
    data = []
    for index, row in enumerate(rows):
        cell_style = STYLES["head_cell"] if index == 0 else STYLES["cell"]
        data.append([Paragraph(inline(c), cell_style) for c in row])
    t = Table(data, colWidths=widths, repeatRows=1)
    commands = [("BACKGROUND", (0, 0), (-1, 0), TEAL),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LINEBELOW", (0, 1), (-1, -1), 0.4, RULE),
                ("LINEBELOW", (0, -1), (-1, -1), 0.9, TEAL),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6)]
    commands += [("BACKGROUND", (0, r), (-1, r), ROW_SHADE) for r in range(2, len(data), 2)]
    commands += [("ALIGN", (i, 0), (i, -1), a) for i, a in enumerate(align)]
    t.setStyle(TableStyle(commands))
    return [t, Spacer(1, 12)]


def caption_markup(text):
    """Bold teal 'Figure N.' / 'Table N.' label followed by the caption text."""
    m = re.match(r"\*\*((?:Figure|Table) \d+\.)\s*(.*?)\*\*\s*(.*)", text)
    if m:                                  # **Table N. Title.** description
        label, title, rest = m.groups()
        return (f'<font name="{F["bold"]}" color="#17665F">{label}</font> '
                f'<b>{inline(title)}</b> {inline(rest)}')
    m = re.match(r"((?:Figure|Table) \d+\.)\s*(.*)", text)
    if not m:
        return inline(text)
    return f'<font name="{F["bold"]}" color="#17665F">{m.group(1)}</font> {inline(m.group(2))}'


def figure(caption, path, width):
    file = ROOT / unquote(path)
    w, h = ImageReader(str(file)).getSize()
    limit = 64 * mm if file.name == "map.png" else 74 * mm
    scale = min(width * 0.86 / w, limit / h)
    image = Image(str(file), width=w * scale, height=h * scale)
    image.hAlign = "CENTER"
    return [image, Spacer(1, 4), Paragraph(caption_markup(caption), STYLES["caption"])]


def blocks(markdown):
    """Split the document into Markdown blocks, keeping fenced code intact."""
    current, fenced = [], False
    for line in markdown.splitlines():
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


CALLOUTS = ("**Objective.**", "**Which method performed best?**", "**Most robust method.**")


def is_heading_part(item):
    """Heading paragraphs and their rule/spacer, which must stay with what follows."""
    if isinstance(item, (Rule, Spacer)):
        return True
    return isinstance(item, Paragraph) and item.style in (STYLES["h2"], STYLES["h3"])


def story(width):
    flow, seen_section = [], False
    source = list(blocks(SOURCE.read_text(encoding="utf-8-sig")))
    for block in source[2:]:                      # Skip the Markdown title and subtitle.
        first = block[0]
        if first.startswith("## "):
            if seen_section:
                # A new section starts a new page only when little room is left.
                flow.append(CondPageBreak(75 * mm))
            seen_section = True
            number, _, name = first[3:].partition(". ")
            heading = Paragraph(f'<font color="#17665F">{escape(number)}</font>&nbsp;&nbsp;'
                                f'{escape(name)}', STYLES["h2"])
            heading.toc_text = f"{number}.  {name}"
            flow += [heading, Rule(width)]
        elif first.startswith("### "):
            flow.append(Paragraph(inline(first[4:]), STYLES["h3"]))
        elif first.startswith("```"):
            code = Preformatted("\n".join(block[1:-1]), STYLES["code"])
            flow += [boxed(code, width, fill=ROW_SHADE, bar=RULE), Spacer(1, 8)]
        elif first.startswith("$$"):
            flow += equation(" ".join(block).strip("$ "), width)
        elif first.startswith("|"):
            flow += table(block, width)
        elif first.startswith("!["):
            caption, path = re.match(r"!\[(.*)\]\((.*)\)", first).groups()
            group = figure(caption, path, width)
            # A heading directly above a figure moves to the next page with it.
            while flow and is_heading_part(flow[-1]) and not isinstance(flow[-1], CondPageBreak):
                group.insert(0, flow.pop())
            flow.append(KeepTogether(group))
        elif first.startswith("- "):
            items = [ListItem(Paragraph(inline(line[2:]), STYLES["body"]), leftIndent=14)
                     for line in block]
            flow.append(ListFlowable(items, bulletType="bullet", start="\u25aa", leftIndent=14,
                                     bulletFontName=F["body"], bulletColor=TEAL,
                                     bulletFontSize=9))
        else:
            text = " ".join(block)
            if text.startswith(CALLOUTS):
                flow += [boxed(Paragraph(inline(text), STYLES["callout"]), width), Spacer(1, 9)]
            elif re.match(r"\*\*(Table|Figure) \d", text) or re.fullmatch(r"\*\*[^*]+\*\*", text):
                # Table titles stay on the same page as their table.
                flow.append(Paragraph(caption_markup(text), STYLES["label"]))
            else:
                flow.append(Paragraph(inline(text), STYLES["body"]))
    return flow


# ---------------------------------------------------------------------------
# Cover page, table of contents and page decoration
# ---------------------------------------------------------------------------
def cover(width):
    """Cover content below the drawn title band: key results, abstract and team."""
    summary = {r["method"]: r for r in csv.DictReader(
        (RESULTS / "summary.csv").open(encoding="utf-8"))}
    robust = list(csv.DictReader((RESULTS / "robustness_summary.csv").open(encoding="utf-8")))
    worst = min(robust, key=lambda r: float(r["success_pct"]))
    tiles = []
    for method, family in (("Value Iteration", "Dynamic programming"),
                           ("Q-learning", "Temporal difference"),
                           ("REINFORCE", "Policy gradient")):
        r = summary[method]
        tiles.append([
            Paragraph(f'<font size="7.5" color="#5B6B70">{family.upper()}</font>', STYLES["cell"]),
            Paragraph(f'<font name="{F["head"]}" size="13.5" color="#1F3A4A">{method}</font>',
                      style("tile_name", leading=19)),
            Paragraph(f'<font name="{F["head"]}" size="26" color="#17665F">'
                      f'{float(r["reward_mean"]):.0f}</font>'
                      f'<font size="9" color="#5B6B70">&nbsp;&nbsp;/ 17 points</font>',
                      style("tile_value", leading=31)),
            Paragraph(f'<font size="8.5" color="#5B6B70">{float(r["success_pct"]):.0f}% success'
                      f' · {1000 * float(r["seconds_mean"]):.1f} ms training</font>',
                      STYLES["cell"]),
        ])
    gap = 5 * mm
    grid = Table([tiles], colWidths=[(width - 2 * gap) / 3 + (gap if i < 2 else 0)
                                     for i in range(3)])
    grid.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), TEAL_TINT),
                              ("LINEABOVE", (0, 0), (-1, 0), 3, TEAL),
                              ("LINEAFTER", (0, 0), (1, 0), gap, colors.white),
                              ("VALIGN", (0, 0), (-1, -1), "TOP"),
                              ("LEFTPADDING", (0, 0), (-1, -1), 10),
                              ("RIGHTPADDING", (0, 0), (-1, -1), 10 + gap / 2),
                              ("TOPPADDING", (0, 0), (-1, -1), 10),
                              ("BOTTOMPADDING", (0, 0), (-1, -1), 12)]))

    abstract = (
        "Three tabular agents learn to cross a 5×5 grid with walls, a one-time coin and a goal. "
        "Value Iteration and Q-learning reach the 17-point optimum in every run, and Value "
        "Iteration does so more than 40 times faster because it plans with the exact model. "
        "REINFORCE always reaches the goal but often settles for the 12-point route without the "
        "coin. When the frozen policies are replayed on three held-out variants (new starts, "
        "slippery moves, a smaller coin), the two value-based agents keep 100% success, while "
        f"REINFORCE falls to {float(worst['success_pct']):.1f}% when it starts away from S.")

    members = Table([[Paragraph(escape(n), style("member", fontSize=10, leading=13)),
                      Paragraph(f'<font color="#5B6B70">{i}</font>',
                                style("member_id", fontSize=10, leading=13, alignment=2))]
                     for n, i in TEAM], colWidths=[width * 0.75, width * 0.25])
    members.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
                                 ("LEFTPADDING", (0, 0), (-1, -1), 0),
                                 ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                                 ("TOPPADDING", (0, 0), (-1, -1), 5),
                                 ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return [
        Spacer(1, 84 * mm),
        Paragraph("RESULTS AT A GLANCE", STYLES["eyebrow"]),
        grid,
        Spacer(1, 9 * mm),
        Paragraph("ABSTRACT", STYLES["eyebrow"]),
        Paragraph(abstract, style("abstract", leading=15.5)),
        Spacer(1, 8 * mm),
        Paragraph("GROUP 20", STYLES["eyebrow"]),
        members,
        NextPageTemplate("body"),
        PageBreak(),
    ]


def draw_cover(canvas, doc):
    width, height = A4
    band = 92 * mm
    left = doc.leftMargin
    canvas.saveState()
    canvas.setFillColor(TEAL_DARK)
    canvas.rect(0, height - band, width, band, stroke=0, fill=1)
    canvas.setFillColor(TEAL)
    canvas.rect(0, height - band, width, 2.5 * mm, stroke=0, fill=1)

    # Faint 5x5 board motif with the coin and the goal, echoing the game.
    size = 10 * mm
    x0, y0 = width - 5 * size - 18 * mm, height - band + 16 * mm
    canvas.setStrokeColor(colors.Color(1, 1, 1, alpha=0.16))
    canvas.setLineWidth(0.6)
    for i in range(6):
        canvas.line(x0 + i * size, y0, x0 + i * size, y0 + 5 * size)
        canvas.line(x0, y0 + i * size, x0 + 5 * size, y0 + i * size)
    canvas.setFillColor(colors.Color(1, 1, 1, alpha=0.12))
    for r, row in enumerate(MAP):
        for c, tile in enumerate(row):
            if tile == "#":
                canvas.rect(x0 + c * size, y0 + (4 - r) * size, size, size, stroke=0, fill=1)
    canvas.setFillColor(colors.HexColor("#91D0AB"))
    canvas.rect(x0 + 4 * size + 1.5, y0 + 1.5, size - 3, size - 3, stroke=0, fill=1)
    canvas.setFillColor(colors.HexColor("#EBA62F"))
    canvas.circle(x0 + 4.5 * size, y0 + 4.5 * size, 2.4 * mm, stroke=0, fill=1)
    canvas.setStrokeColor(colors.HexColor("#A9D3CC"))
    canvas.setLineWidth(2)
    path = canvas.beginPath()
    path.moveTo(x0 + 0.5 * size, y0 + 4.5 * size)
    path.lineTo(x0 + 4.5 * size, y0 + 4.5 * size)
    path.lineTo(x0 + 4.5 * size, y0 + 0.5 * size)
    canvas.drawPath(path, stroke=1, fill=0)

    canvas.setFillColor(colors.HexColor("#A9D3CC"))
    canvas.setFont(F["bold"], 8.5)
    canvas.drawString(left, height - 20 * mm,
                      "ALAMEIN INTERNATIONAL UNIVERSITY  ·  FACULTY OF COMPUTER SCIENCE & ENGINEERING")
    canvas.setFillColor(colors.white)
    canvas.setFont(F["head"], 34)
    canvas.drawString(left, height - 40 * mm, "Learning to Navigate")
    canvas.drawString(left, height - 53 * mm, "Gridworld")
    canvas.setFont(F["body"], 11)
    canvas.setFillColor(colors.HexColor("#D7ECE8"))
    lines, line = [], ""
    for word in SUBTITLE.split():
        trial = f"{line} {word}".strip()
        if pdfmetrics.stringWidth(trial, F["body"], 11) > 100 * mm:
            lines.append(line)
            line = word
        else:
            line = trial
    lines.append(line)
    for i, text in enumerate(lines):
        canvas.drawString(left, height - 63 * mm - i * 5.2 * mm, text)
    canvas.setFont(F["bold"], 9)
    canvas.setFillColor(colors.white)
    canvas.drawString(left, height - band + 8 * mm,
                      f"{COURSE}   ·   Fall 2026   ·   Project report")

    canvas.setFont(F["body"], 8.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(left, 13 * mm, DATE)
    canvas.drawRightString(width - doc.rightMargin, 13 * mm, f"Code and data: {REPO}")
    canvas.restoreState()


def draw_body(canvas, doc):
    """Running header and footer on body pages."""
    width, height = A4
    canvas.saveState()
    canvas.setFillColor(TEAL)
    canvas.rect(0, height - 5, width, 5, stroke=0, fill=1)
    canvas.setFont(F["bold"], 8)
    canvas.setFillColor(INK)
    canvas.drawString(doc.leftMargin, height - 14 * mm, TITLE)
    canvas.setFont(F["body"], 8)
    canvas.setFillColor(MUTED)
    canvas.drawRightString(width - doc.rightMargin, height - 14 * mm,
                           "AIE322  ·  Group 20  ·  Fall 2026")
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.5)
    canvas.line(doc.leftMargin, height - 16 * mm, width - doc.rightMargin, height - 16 * mm)
    canvas.line(doc.leftMargin, 15 * mm, width - doc.rightMargin, 15 * mm)
    canvas.drawString(doc.leftMargin, 10.5 * mm, "Alamein International University")
    canvas.setFont(F["bold"], 8.5)
    canvas.setFillColor(TEAL)
    canvas.drawRightString(width - doc.rightMargin, 10.5 * mm, f"{doc.page:02d}")
    canvas.restoreState()


class ReportDoc(BaseDocTemplate):
    def __init__(self, filename, **kw):
        super().__init__(filename, **kw)
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="main",
                      leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        self.addPageTemplates([PageTemplate("cover", [frame], onPage=draw_cover),
                               PageTemplate("body", [frame], onPage=draw_body)])

    def afterFlowable(self, flowable):
        """Register section headings in the table of contents."""
        text = getattr(flowable, "toc_text", None)
        if text:
            self.notify("TOCEntry", (0, text, self.page))


def main():
    draw_map()
    doc = ReportDoc(str(TARGET), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                    topMargin=24 * mm, bottomMargin=22 * mm, title=TITLE,
                    author="AIE322 Group 20", subject=COURSE)
    toc = TableOfContents(dotsMinLevel=0)
    toc.levelStyles = [STYLES["toc0"]]
    contents = [Paragraph("Contents", STYLES["h2"]), Rule(doc.width), toc,
                PageBreak()]
    doc.multiBuild(cover(doc.width) + contents + story(doc.width))
    print(f"Wrote {TARGET.name}")


if __name__ == "__main__":
    main()
