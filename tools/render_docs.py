"""Render the beginner guide and technical report from their Markdown sources."""
import argparse
from html import escape
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.platypus import BaseDocTemplate, Frame, Image, KeepTogether, PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle

BLUE = colors.HexColor("#17334b")
TEAL = colors.HexColor("#1a767f")
INK = colors.HexColor("#213243")
MUTED = colors.HexColor("#526579")

def friendly(value):
    return value.translate(str.maketrans({"–":"-", "—":"-", "“":'"', "”":'"',
                                         "‘":"'", "’":"'", "→":" to ", "×":"x"}))

def markup(text):
    text = escape(friendly(text))
    text = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", text)
    return re.sub(r"`([^`]+)`", r"<font name='Courier'>\1</font>", text)

def render(source, destination, label):
    body = ParagraphStyle("body", fontName="Helvetica", fontSize=10.5, leading=15,
                          textColor=INK, spaceAfter=9, alignment=TA_LEFT)
    title = ParagraphStyle("title", parent=body, fontName="Helvetica-Bold",
                           fontSize=29, leading=33, textColor=BLUE, spaceBefore=13, spaceAfter=14)
    heading = ParagraphStyle("heading", parent=body, fontName="Helvetica-Bold",
                             fontSize=15, leading=18, textColor=BLUE, spaceBefore=14,
                             spaceAfter=6, keepWithNext=True)
    small = ParagraphStyle("small", parent=body, fontSize=9, leading=12, spaceAfter=0)
    tablehead = ParagraphStyle("tablehead", parent=small, fontName="Helvetica-Bold", textColor=colors.white)
    doc = BaseDocTemplate(str(destination), pagesize=A4, leftMargin=44, rightMargin=44,
                          topMargin=64, bottomMargin=52, title=label)
    def furniture(canvas, current):
        w,h=A4
        canvas.setFillColor(TEAL)
        canvas.rect(44,h-41,18,4,stroke=0,fill=1)
        canvas.setFillColor(BLUE)
        canvas.setFont("Helvetica-Bold",9)
        canvas.drawString(70,h-41,"POLICY RAG  /  MLOPS ASSIGNMENT 03")
        canvas.setStrokeColor(colors.HexColor("#cbd7df"))
        canvas.line(44,41,w-44,41)
        canvas.setFillColor(MUTED)
        canvas.setFont("Helvetica",8)
        canvas.drawString(44,28,label.upper())
        canvas.drawRightString(w-44,28,str(current.page))
    doc.addPageTemplates(PageTemplate(id="a4", frames=[Frame(doc.leftMargin,doc.bottomMargin,
                         doc.width,doc.height,leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)],
                         onPage=furniture))
    story, table_rows = [], []
    def flush_table():
        if not table_rows:
            return
        col_count=len(table_rows[0])
        widths=([doc.width*.25,doc.width*.75] if col_count==2 else
                [doc.width/col_count]*col_count)
        rows=[[Paragraph(markup(x), tablehead if i==0 else small) for x in cells]
              for i,cells in enumerate(table_rows)]
        tbl=Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
        tbl.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(-1,0),BLUE),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#f0f5f7"),colors.white]),
            ("LINEBELOW",(0,0),(-1,-1),.25,colors.HexColor("#cbd7df")),
            ("VALIGN",(0,0),(-1,-1),"TOP"),
            ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5)]))
        story.extend([tbl,Spacer(1,9)])
        table_rows.clear()
    for raw in source.read_text().splitlines():
        line=raw.strip()
        if line.startswith("|"):
            if not re.fullmatch(r"[|:\s-]+",line):
                table_rows.append([col.strip() for col in line[1:-1].split("|")])
            continue
        flush_table()
        if not line:
            continue
        if line == "<PAGE>":
            story.append(PageBreak())
        elif line.startswith("## "):
            story.append(Paragraph(markup(line[3:]), heading))
        elif line.startswith("# "):
            story.append(Paragraph(markup(line[2:]), title))
        elif line.startswith("!["):
            alt, reference=line[2:-1].split("](",1)
            path=(source.parent/reference).resolve()
            w,h=ImageReader(str(path)).getSize()
            story.append(KeepTogether([Image(str(path),width=doc.width,height=doc.width*h/w),
                                       Paragraph(markup(alt),small),Spacer(1,8)]))
        else:
            story.append(Paragraph(markup(line),body))
    flush_table()
    doc.build(story)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("destination",type=Path)
    p.add_argument("label")
    a=p.parse_args()
    render(a.source,a.destination,a.label)
