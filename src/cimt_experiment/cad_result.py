"""Rótulos compartilhados entre a tela de resultado e o PDF do Arteria."""

from dataclasses import dataclass

from .cad_inference import CLASSIFICATION_THRESHOLD


SCORE_LABEL = "Pontuação para espessamento"
PROFESSIONAL_NOTE = "Resultado de apoio à avaliação profissional."
SCORE_NOTE = "A porcentagem não representa a chance de o paciente ter espessamento."
UNTRAINED_NOTE = "O modelo ainda não foi treinado. Não use este resultado na avaliação de pacientes."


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
        raise ValueError("A pontuação deve estar entre 0 e 1.")

    value = score * 100
    cutoff = CLASSIFICATION_THRESHOLD * 100
    cutoff_percent = f"{cutoff:g}%".replace(".", ",")
    meets_cutoff = score >= CLASSIFICATION_THRESHOLD
    # Evita apresentar 50,0% para valores que de fato ficaram abaixo de 50%.
    if score == CLASSIFICATION_THRESHOLD:
        percent = f"{cutoff:.1f}%".replace(".", ",")
        relation = "No ponto de corte"
    else:
        relation = "Acima do ponto de corte" if meets_cutoff else "Abaixo do ponto de corte"
        for digits in range(1, 5):
            rounded = f"{value:.{digits}f}"
            if float(rounded) != cutoff:
                percent = rounded.replace(".", ",") + "%"
                break
        else:
            percent = ("Mais de " if meets_cutoff else "Menos de ") + cutoff_percent

    classification = (
        "Indicação de espessamento carotídeo"
        if meets_cutoff else "Sem indicação de espessamento carotídeo"
    )
    return ResultPresentation(
        percent=percent, value=value, cutoff=cutoff, cutoff_label=f"Ponto de corte: {cutoff_percent}",
        classification=classification, relation=relation, meets_cutoff=meets_cutoff,
    )
