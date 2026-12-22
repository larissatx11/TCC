"""Relatório PDF identificado, gerado em memória e sem persistência no servidor."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image

from .cad_result import PROFESSIONAL_NOTE, SCORE_LABEL, SCORE_NOTE, present_result


def build_analysis_pdf(
    right: Image.Image,
    left: Image.Image,
    *,
    model_tag: str,
    strategy: str | None,
    score: float,
    weights_trained: bool,
    logo_path: Path,
    patient_name: str | None = None,
    patient_age: float | None = None,
    patient_gender: str | None = None,
) -> bytes:
    """Exporta as imagens, a saída do modelo e a situação dos pesos."""
    from reportlab.lib.colors import HexColor
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Paragraph

    result = present_result(score)
    deep = "#38254F"
    ink = "#252334"
    border = "#E2DFE8"
    paper = BytesIO()
    pdf = Canvas(paper, pagesize=A4, pageCompression=1)
    # PT: Relatório de análise bilateral; Sistema de apoio à avaliação profissional.
    pdf.setTitle("Arteria - Bilateral analysis report")
    pdf.setAuthor("Arteria")
    width, height = A4
    margin = 44
    content_width = width - 2 * margin

    def label(value: str, x: float, y: float, size: float, *, color=ink, bold=False) -> None:
        pdf.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        pdf.setFillColor(HexColor(color))
        pdf.drawString(x, y, value)

    def rule(y: float) -> None:
        pdf.setStrokeColor(HexColor(border))
        pdf.line(margin, y, width - margin, y)

    def card(x: float, y: float, w: float, h: float, background: str, *, stroke=False) -> None:
        pdf.setFillColor(HexColor(background))
        pdf.setStrokeColor(HexColor(border))
        pdf.roundRect(x, y, w, h, 9, stroke=int(stroke), fill=1)

    with Image.open(logo_path) as logo:
        pdf.drawImage(ImageReader(logo), margin, height - 77, 50, 37,
                      preserveAspectRatio=True, mask="auto")
    label("arteria", margin + 51, height - 60, 20, color=deep, bold=True)
    label("Retinal Vascular Intelligence", margin + 51, height - 75, 9.5, color=deep)
    rule(height - 92)

    pdf.setFillColor(HexColor(ink))
    pdf.setFont("Helvetica-Bold", 21)
    pdf.drawCentredString(width / 2, 718, "Bilateral analysis report")
    pdf.setFont("Helvetica", 11)
    pdf.drawCentredString(width / 2, 700, "System for supporting professional assessment")
    if not weights_trained:
        label("Untrained model: do not use for patient assessment.",
              margin, 681, 9, bold=True)

    label("Patient information", margin, 654, 14, bold=True)
    name = " ".join((patient_name or "Not provided").split())
    if len(name) > 120:
        raise ValueError("The patient name must not exceed 120 characters.")
    # Escapa marcação e quebra nomes longos sem invadir a linha seguinte.
    name_paragraph = Paragraph(
        f"Name: {escape(name)}",
        ParagraphStyle("patient", fontName="Helvetica", fontSize=10.5,
                       leading=14, textColor=HexColor(ink)),
    )
    _, name_height = name_paragraph.wrap(content_width, 42)
    name_bottom = 638 - name_height
    name_paragraph.drawOn(pdf, margin, name_bottom)
    demographics_y = name_bottom - 18
    age_text = "Not provided" if patient_age is None else f"{patient_age:g} years"
    label(f"Age: {age_text}", margin, demographics_y, 10.5)
    label(f"Sex: {patient_gender or 'Not provided'}", margin + 200, demographics_y, 10.5)

    images_heading_y = demographics_y - 40
    label("Images used in the analysis", margin, images_heading_y, 14, bold=True)
    label("Fundus photographs after preparation by the system.", margin, images_heading_y - 17, 10)
    gap = 14
    frame_width = (content_width - gap) / 2
    frame_y = 311
    frame_height = images_heading_y - 33 - frame_y
    for index, (image, eye) in enumerate(((left, "Left eye (OS)"), (right, "Right eye (OD)"))):
        x = margin + index * (frame_width + gap)
        card(x, frame_y, frame_width, frame_height, "#171717")
        pdf.drawImage(
            ImageReader(image.convert("RGB")), x + 9, frame_y + 9,
            frame_width - 18, frame_height - 18, preserveAspectRatio=True, anchor="c",
        )
        label(eye, x, 293, 11, bold=True)

    # Resultado sobre o fundo branco, sem cartão ou caixa colorida.
    x = margin
    right_edge = width - x
    label("Analysis result", x, 251, 14, bold=True)
    result_color = ("#A33346" if result.meets_cutoff else "#33A340") if weights_trained else ink
    label(result.classification, x, 230, 12, color=result_color, bold=True)
    label(SCORE_LABEL, x, 205, 10.5)
    label(result.percent, x, 175, 25, bold=True)

    bar_width, bar_y, bar_height = right_edge - x, 158, 6
    fill_width = bar_width * result.value / 100
    pdf.setFillColor(HexColor("#E2DFE8"))
    pdf.roundRect(x, bar_y, bar_width, bar_height, bar_height / 2, stroke=0, fill=1)
    if fill_width > 0:
        pdf.setFillColor(HexColor("#5B3D85"))
        pdf.roundRect(x, bar_y, fill_width, bar_height, min(fill_width, bar_height) / 2,
                      stroke=0, fill=1)
    marker = x + bar_width * result.cutoff / 100
    pdf.setStrokeColor(HexColor(ink))
    pdf.setLineWidth(1)
    pdf.line(marker, bar_y - 3, marker, bar_y + bar_height + 3)
    label("0%", x, 141, 9)
    pdf.drawCentredString(marker, 141, result.cutoff_label)
    pdf.drawRightString(right_edge, 141, "100%")
    label(result.relation, x, 123, 10, bold=True)

    rule(92)
    label(PROFESSIONAL_NOTE, margin, 75, 10, color=deep, bold=True)
    label(SCORE_NOTE, margin, 60, 9, color='#625B70')
    label("This document contains personal information. Share only with authorized persons.",
          margin, 45, 8, color='#625B70')
    pdf.showPage()
    pdf.save()
    return paper.getvalue()
