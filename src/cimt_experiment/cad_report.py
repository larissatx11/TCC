"""Relatório PDF da análise bilateral, gerado em memória e sem identificadores."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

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
) -> bytes:
    """Exporta as imagens, a saída do modelo e a situação dos pesos."""
    from reportlab.lib.colors import HexColor
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen.canvas import Canvas

    result = present_result(score)
    deep = "#38254F"
    muted = "#625C70"
    ink = "#252334"
    border = "#E2DFE8"
    paper = BytesIO()
    pdf = Canvas(paper, pagesize=A4, pageCompression=1)
    pdf.setTitle("Arteria - Relatório de análise bilateral")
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
        pdf.drawImage(ImageReader(logo), margin, height - 77, 40, 27,
                      preserveAspectRatio=True, mask="auto")
    label("arteria", margin + 51, height - 60, 20, color=deep, bold=True)
    label("Inteligência Vascular Retiniana", margin + 51, height - 75, 9.5, color=muted)
    rule(height - 92)

    label("Relatório de análise bilateral", margin, 710, 24, color=deep, bold=True)
    label("Sistema de apoio à avaliação profissional", margin, 688, 11, color=muted)
    if not weights_trained:
        card(margin, 640, 285, 26, "#FBF2E2")
        label("Modelo não treinado: não utilizar na avaliação de pacientes.",
              margin + 10, 649, 9, color="#94600D", bold=True)

    label("Imagens usadas na análise", margin, 599, 15, color=deep, bold=True)
    label("Retinografias após o preparo das imagens pelo sistema.", margin, 581, 10, color=muted)
    gap = 14
    frame_width = (content_width - gap) / 2
    frame_y, frame_height = 340, 225
    for index, (image, eye) in enumerate(((right, "Olho direito (OD)"), (left, "Olho esquerdo (OE)"))):
        x = margin + index * (frame_width + gap)
        card(x, frame_y, frame_width, frame_height, "#171717")
        pdf.drawImage(
            ImageReader(image.convert("RGB")), x + 9, frame_y + 9,
            frame_width - 18, frame_height - 18, preserveAspectRatio=True, anchor="c",
        )
        label(eye, x, 321, 11, color=deep, bold=True)

    card(margin, 142, content_width, 161, "#F7F7FA", stroke=True)
    x = margin + 15
    right_edge = width - x
    label("Resultado da análise", x, 279, 14, color=deep, bold=True)
    accent = ("#A33346" if result.meets_cutoff else "#176B52") if weights_trained else "#94600D"
    label(result.classification, x, 257, 12, color=accent, bold=True)
    label(result.percent, x, 226, 25, color=deep, bold=True)
    score_label_x = x + pdf.stringWidth(result.percent, "Helvetica-Bold", 25) + 12
    label(SCORE_LABEL, score_label_x, 230, 11, color=muted)

    bar_width, bar_y, bar_height = right_edge - x, 207, 6
    fill_width = bar_width * result.value / 100
    pdf.setFillColor(HexColor("#EEE8F7"))
    pdf.roundRect(x, bar_y, bar_width, bar_height, bar_height / 2, stroke=0, fill=1)
    if fill_width > 0:
        pdf.setFillColor(HexColor("#5B3D85"))
        pdf.roundRect(x, bar_y, fill_width, bar_height, min(fill_width, bar_height) / 2,
                      stroke=0, fill=1)
    marker = x + bar_width * result.cutoff / 100
    pdf.setStrokeColor(HexColor(ink))
    pdf.setLineWidth(1)
    pdf.line(marker, bar_y - 3, marker, bar_y + bar_height + 3)
    label("0%", x, 192, 9, color=muted)
    pdf.drawCentredString(marker, 192, result.cutoff_label)
    pdf.drawRightString(right_edge, 192, "100%")
    label(result.relation, x, 175, 10, color=deep, bold=True)
    label(f"Modelo: {model_tag}", x, 155, 9, color=muted)
    if strategy is not None:
        display_strategy = {"full": "completo", "partial": "parcial"}.get(strategy, strategy)
        label(f"Ajuste do modelo: {display_strategy}", margin + 250, 155, 9, color=muted)

    rule(107)
    label(PROFESSIONAL_NOTE, margin, 88, 10, color=deep, bold=True)
    label(SCORE_NOTE, margin, 72, 9, color=muted)
    pdf.showPage()
    pdf.save()
    return paper.getvalue()
