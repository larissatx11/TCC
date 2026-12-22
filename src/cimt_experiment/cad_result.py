"""Rótulos compartilhados entre a tela de resultado e o PDF do Arteria."""

from dataclasses import dataclass

from .cad_inference import CLASSIFICATION_THRESHOLD


# PT: Pontuação para espessamento; Resultado de apoio à avaliação profissional.
# PT: A porcentagem não representa a chance de o paciente ter espessamento.
# PT: O modelo ainda não foi treinado. Não use este resultado na avaliação de pacientes.
SCORE_LABEL = "Score for carotid thickening"
PROFESSIONAL_NOTE = "Result intended to support professional assessment."
SCORE_NOTE = "The percentage is not the patient's probability of having carotid thickening."
UNTRAINED_NOTE = "The model is untrained. Do not use this result to assess patients."


@dataclass(frozen=True)
class ResultPresentation:
    percent: str
    value: float
    cutoff: float
    cutoff_label: str
    classification: str
    relation: str
    meets_cutoff: bool


def present_result(score: float) -> ResultPresentation:
    if not 0 <= score <= 1:
        raise ValueError("The score must be between 0 and 1.")

    value = score * 100
    cutoff = CLASSIFICATION_THRESHOLD * 100
    cutoff_percent = f"{cutoff:g}%"
    meets_cutoff = score >= CLASSIFICATION_THRESHOLD
    # Evita apresentar 50,0% para valores que de fato ficaram abaixo de 50%.
    if score == CLASSIFICATION_THRESHOLD:
        percent = f"{cutoff:.1f}%"
        relation = "At the cutoff"
    else:
        relation = "Above the cutoff" if meets_cutoff else "Below the cutoff"
        for digits in range(1, 5):
            rounded = f"{value:.{digits}f}"
            if float(rounded) != cutoff:
                percent = rounded + "%"
                break
        else:
            percent = ("More than " if meets_cutoff else "Less than ") + cutoff_percent

    classification = (
        "Indication of carotid thickening"
        if meets_cutoff else "No indication of carotid thickening"
    )
    return ResultPresentation(
        percent=percent, value=value, cutoff=cutoff, cutoff_label=f"Cutoff: {cutoff_percent}",
        classification=classification, relation=relation, meets_cutoff=meets_cutoff,
    )
