"""PDF prediction report (ReportLab)."""

from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

NAVY = colors.HexColor("#16213e")
PINK = colors.HexColor("#e8529a")
LIGHT = colors.HexColor("#eef1f8")
RISK_COLORS = {"Low": "#1f8a5b", "Medium": "#c98a00", "High": "#c0392b"}


def _table(rows, widths, header=True):
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    style = [
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c9d0e0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                  ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    t.setStyle(TableStyle(style))
    return t


def build_pdf(rec):
    """rec: dict with label, created_at, role, predicted, risk, success_pct, probs,
    inputs [(label, value)], factors, method, roadmap, issues, trained_on."""
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                            title="EduGuard prediction report")
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=NAVY, alignment=0, fontSize=22, spaceAfter=2)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=NAVY, fontSize=13, spaceBefore=12, spaceAfter=6)
    body = ParagraphStyle("body", parent=ss["BodyText"], fontSize=9.5, leading=13)
    small = ParagraphStyle("small", parent=body, fontSize=8, textColor=colors.HexColor("#555555"))
    cell = ParagraphStyle("cell", parent=body, fontSize=9, leading=11.5)

    risk_hex = RISK_COLORS.get(rec["risk"], "#444444")
    s = [
        Paragraph("EduGuard prediction report", h1),
        Paragraph(f"{escape(rec['label'])} &nbsp;|&nbsp; {escape(rec['created_at'])} &nbsp;|&nbsp; "
                  f"requested by: {escape(rec['requested_by'])}", small),
        Spacer(1, 10),
        Paragraph(f"Predicted outcome: <b>{escape(rec['predicted'])}</b> &nbsp;&nbsp; "
                  f"Risk level: <font color='{risk_hex}'><b>{escape(rec['risk'])}</b></font> &nbsp;&nbsp; "
                  f"Chance of Pass or Distinction: <b>{rec['success_pct']:.0f}%</b>", body),
        Spacer(1, 6),
    ]
    s.append(_table([["Outcome", "Probability"]] +
                    [[n, f"{p * 100:.1f}%"] for n, p in rec["probs"]], [6 * cm, 4 * cm]))

    s.append(Paragraph(f"What drives this prediction ({escape(rec['method'])})", h2))
    rows = [["Factor", "Student", "Typical", "Effect on success"]]
    for f in rec["factors"]:
        eff = ("Helps " if f["direction"] == "helps" else "Hurts ") + f"({abs(f['share']):.0f}%)"
        rows.append([Paragraph(escape(f["label"]), cell), f"{f['value']:.2f}", f"{f['typical']:.2f}", eff])
    s.append(_table(rows, [7 * cm, 2.6 * cm, 2.6 * cm, 3.6 * cm]))

    s.append(Paragraph("14-day intervention roadmap", h2))
    rows = [["Day", "Focus", "Tasks"]]
    for d in rec["roadmap"]:
        rows.append([str(d["day"]), Paragraph(escape(d["phase"]), cell),
                     Paragraph("<br/>".join("&bull; " + escape(t) for t in d["tasks"]), cell)])
    s.append(_table(rows, [1.2 * cm, 3.4 * cm, 12.2 * cm]))

    s.append(Paragraph("Student data used", h2))
    s.append(_table([["Indicator", "Value"]] + [[Paragraph(escape(k), cell), str(v)] for k, v in rec["inputs"]],
                    [10 * cm, 6 * cm]))

    note = ("This report supports teachers and students; it must not be the only basis for any decision. "
            "Predictions are estimates and can be wrong.")
    if rec.get("trained_on") == "demo":
        note += " This model was trained on SYNTHETIC demo data, not real students."
    s += [Spacer(1, 12), Paragraph(note, small)]

    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#777777"))
        canvas.drawString(2 * cm, 1.1 * cm, "EduGuard  |  Confidential student information")
        canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Page {document.page}")
        canvas.setFillColor(PINK)
        canvas.rect(0, A4[1] - 0.45 * cm, A4[0], 0.45 * cm, stroke=0, fill=1)
        canvas.restoreState()

    doc.build(s, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()
