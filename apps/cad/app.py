"""Interface de análise bilateral do sistema Arteria."""

from __future__ import annotations

import logging
import os
from base64 import b64encode
from pathlib import Path

import streamlit as st
import yaml
from PIL import Image

import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))

print("RAIZ:", PROJECT_ROOT)
print("SRC:", SRC_PATH)
print("SRC EXISTE:", SRC_PATH.exists())
print("PACOTE EXISTE:", (SRC_PATH / "cimt_experiment").exists())
print("ARQUIVOS:", list((SRC_PATH / "cimt_experiment").glob("*.py"))
      if (SRC_PATH / "cimt_experiment").exists() else "PASTA NÃO ENCONTRADA")
print("PYTHON PATH:", sys.path[:5])

from cimt_experiment.cad_inference import (
    CLASSIFICATION_THRESHOLD,
    CADInputError,
    CADModelError,
    load_predictor,
    prepare_case,
)
from cimt_experiment.cad_report import build_analysis_pdf
from cimt_experiment.cad_result import (
    PROFESSIONAL_NOTE,
    SCORE_LABEL,
    SCORE_NOTE,
    UNTRAINED_NOTE,
    present_result,
)
from cimt_experiment.config import load_config
from cimt_experiment.cad_weights import DEFAULT_CHECKPOINT, download_default_checkpoint


APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parents[1]
LOGO_PURPLE = APP_DIR / "logo" / "logo-roxo.png"
LOGO_PEQUENA_PURPLE = APP_DIR / "logo" / "logo-pequena-roxo.png"
LOGO_WHITE = APP_DIR / "logo" / "logo-branco.png"
LOGGER = logging.getLogger(__name__)
# PT: Não foi possível disponibilizar o modelo. Procure a equipe responsável.
MODEL_UNAVAILABLE = "The model is unavailable. Please contact the support team."


def _local_path(value: str) -> Path:
    path = Path(value).expanduser()
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


@st.cache_resource(show_spinner=False)
def _remote_checkpoint() -> Path:
    # Evita repetir a consulta e o hash a cada interação com o formulário.
    return download_default_checkpoint()


@st.cache_resource(show_spinner=False)
def _model_resource(
    config_path: Path, config_version: int,
    checkpoint_path: Path, checkpoint_version: int,
    device_name: str, require_trained: bool,
):
    # As versões participam da chave de cache para recarregar arquivos alterados.
    # Nenhum dado do formulário entra neste cache.
    return load_predictor(
        load_config(config_path), checkpoint_path,
        device_name=device_name, require_trained=require_trained,
    )


def _brand(logo: Path, *, variant: str) -> None:
    encoded = b64encode(logo.read_bytes()).decode("ascii")
    st.html(
        f'<div class="arteria-brand arteria-brand--{variant}">'
        f'<img class="arteria-brand-mark" src="data:image/png;base64,{encoded}" alt="">'
        '<div><span class="arteria-brand-name">arteria</span>'
        '<div class="arteria-brand-line">Retinal Vascular Intelligence</div></div>'
        '</div>'
    )


def _sidebar(analysis, about, current) -> None:
    with st.sidebar:
        _brand(LOGO_WHITE, variant="sidebar")
        with st.container(key="arteria_menu", gap=None):
            for key, page in (("analise", analysis), ("sobre", about)):
                with st.container(key=f"arteria_menu_{key}", gap=None):
                    active = page.url_path == current.url_path
                    with st.container(key="arteria_menu_active" if active else None, gap=None):
                        st.page_link(page, label=page.title, width="stretch")
        st.html(
            '<div class="arteria-sidebar-note">Supports professional assessment<br>'
            'Does not replace diagnostic examination.</div>'
        )


def _about() -> None:
    # Texto original em português (página Sobre):
    # O Arteria foi desenvolvido em um Trabalho de Conclusão de Curso (TCC) que
    # investiga se fotografias do fundo dos dois olhos ajudam a identificar pacientes
    # com espessamento da parede das carótidas. A retina permite observar pequenos
    # vasos sanguíneos, o que motivou a investigação de uma possível relação entre
    # os padrões dessas imagens e a medida obtida no ultrassom. O trabalho comparou
    # diferentes redes neurais e avaliou se acrescentar idade e gênero às imagens
    # ajudava na classificação.
    # O que é espessamento carotídeo? As carótidas são artérias do pescoço que levam
    # sangue ao cérebro. A espessura íntima-média carotídea (CIMT, na sigla em inglês)
    # é a medida conjunta das duas camadas internas da parede da artéria. Essa medida
    # pode ser obtida por ultrassonografia e estudada como um marcador de saúde vascular.
    # Espessamento da parede não significa, por si só, presença de placa ou estreitamento.
    # Quais exames foram usados no estudo? A base pública China-Fundus-CIMT reúne
    # dados de 2.903 pacientes, com fotografias dos dois olhos, medidas de CIMT,
    # idade e gênero. As retinografias foram analisadas pelo modelo; a ultrassonografia
    # forneceu a medida de referência. Medidas a partir de 0,9 mm foram classificadas
    # como espessamento.
    # Como o Arteria analisa as imagens? Prepara as duas fotografias, usa a mesma
    # rede neural para cada olho e reúne essas informações com idade e gênero. A
    # pontuação vai de 0% a 100%; o sistema não recebe ultrassom nem mede CIMT.
    # A partir de 50%, indica espessamento; abaixo de 50%, sem indicação, o que
    # não descarta a condição. O ponto de corte se aplica à pontuação do modelo.
    # Limites e privacidade: o sistema não substitui ultrassom ou avaliação clínica;
    # outras populações e equipamentos requerem validação externa. Não use um modelo
    # não treinado na avaliação de pacientes. Use apenas imagens autorizadas. O sistema
    # não mantém histórico nem salva imagens ou resultados; o relatório pode ser baixado.
    cutoff = f"{CLASSIFICATION_THRESHOLD:.0%}"
    st.title("About Arteria", anchor=False)
    with st.container(border=True, key="arteria_about"):
        _brand(LOGO_WHITE, variant="hero")

        with st.container(key="arteria_about_content"):
            st.markdown(
                "Arteria was developed as part of an undergraduate thesis investigating whether "
                "fundus photographs of both eyes can help identify carotid wall thickening. "
                "The retina provides a view of small blood vessels, motivating an investigation "
                "of the relationship between image patterns and ultrasound measurements. "
                "The study compared neural networks and assessed whether adding age and sex "
                "to the images improved classification."
            )

            st.header("What is carotid thickening?", anchor=False)
            st.markdown(
                "The carotid arteries carry blood to the brain. Carotid intima-media thickness "
                "(CIMT) is the combined thickness of the two inner layers of the artery wall. "
                "It can be measured by ultrasound and studied as a marker of vascular health. "
                "Wall thickening alone does not establish the presence of plaque or artery narrowing."
            )

            st.header("Which examinations were used in the study?", anchor=False)
            st.markdown(
                "The study used the public **China-Fundus-CIMT** dataset, comprising 2,903 "
                "patients with photographs of both eyes, CIMT measurements, age and sex. "
                "The two examinations served different purposes:\n\n"
                "- **Fundus photography:** shows the retina and its vessels. Photographs of "
                "the right and left eyes were analyzed by the model.\n"
                "- **Carotid ultrasound:** provided the reference measurement in millimeters "
                "for training and evaluation. Values of **0.9 mm or more** were classified as thickened."
            )

            st.header("How does Arteria analyze the images?", anchor=False)
            st.markdown(
                "The system prepares both photographs and uses the same neural network to "
                "extract information from each eye. It combines this information with age "
                "and sex to produce a score from 0% to 100%. It does not receive ultrasound "
                "images or measure carotid thickness in millimeters."
            )
            st.markdown(
                f"At **{cutoff}** or above, the system indicates **carotid thickening**. "
                f"Below **{cutoff}**, it indicates **no carotid thickening**, which does not "
                "rule out the condition. This threshold applies to the model score, not the ultrasound measurement. "
                f"{SCORE_NOTE}"
            )

            st.header("Limitations and privacy", anchor=False)
            st.markdown(
                f"{PROFESSIONAL_NOTE} Arteria does not replace ultrasound or clinical assessment. "
                "Performance in other populations and with other equipment requires external validation. "
                "If the model is identified as untrained, its score must not be used to assess patients."
            )
            st.markdown(
                "Use only authorized images. The system does not keep a history or save images "
                "or results. A PDF report can be downloaded after the analysis."
            )

            st.header("References", anchor=False)
            st.markdown(
                "- [China-Fundus-CIMT dataset article](https://doi.org/10.1038/s41597-025-04930-z)\n"
                "- [Brazilian recommendations for carotid and vertebral ultrasound]"
                "(https://www.scielo.br/j/abc/a/NtNNMWrsfxjzdwzh8VH5vKN/?lang=pt)"
            )


def _result_html(score: float, *, weights_trained: bool) -> str:
    result = present_result(score)
    if weights_trained:
        variant = "positive" if result.meets_cutoff else "negative"
        icon = "!" if result.meets_cutoff else "✓"
    else:
        variant, icon = "untrained", "!"
    return (
        f'<div class="arteria-result arteria-result--{variant}">'
        '<div class="arteria-result-status">'
        f'<span class="arteria-result-icon" aria-hidden="true">{icon}</span>'
        f'<span>{result.classification}</span></div>'
        '<div class="arteria-result-summary">'
        f'<strong class="arteria-result-value">{result.percent}</strong>'
        f'<span class="arteria-result-score-label">{SCORE_LABEL}</span></div>'
        f'<div class="arteria-result-track" role="meter" aria-label="{SCORE_LABEL}" '
        f'aria-valuemin="0" aria-valuemax="100" aria-valuenow="{result.value:.12f}" '
        f'aria-valuetext="{result.percent}. {result.relation}. {result.cutoff_label}." '
        f'style="--score: {result.value:.12f}%; --cutoff: {result.cutoff:g}%;">'
        '<div class="arteria-result-fill"></div><div class="arteria-result-marker"></div></div>'
        '<div class="arteria-result-scale" aria-hidden="true">'
        f'<span>0%</span><span>{result.cutoff_label}</span><span>100%</span></div>'
        f'<div class="arteria-result-relation">{result.relation}.</div></div>'
    )


def main() -> None:
    with Image.open(LOGO_PEQUENA_PURPLE) as icon:
        st.set_page_config(
            page_title="Arteria | Retinal Vascular Intelligence",
            page_icon=icon.copy(),
            layout="wide",
            initial_sidebar_state="auto",
        )
    st.html(APP_DIR / "theme.css")
    # PT: Nova análise; Sobre.
    analysis = st.Page(_analysis, title="New analysis", default=True)
    about = st.Page(_about, title="About", url_path="sobre")
    current = st.navigation([analysis, about], position="hidden")
    _sidebar(analysis, about, current)
    current.run()


def _analysis() -> None:
    # PT: Análise bilateral; Nova análise.
    st.html('<div class="arteria-kicker">Bilateral analysis</div>')
    st.title("New analysis", anchor=False)
    st.html(
        '<div class="arteria-lead">Assessment of signs of carotid thickening '
        'using retinal images.</div>'
    )

    config_path = _local_path(os.environ.get("CIMT_CAD_CONFIG", "config.yaml"))
    checkpoint_value = os.environ.get("CIMT_CAD_CHECKPOINT", "").strip() or DEFAULT_CHECKPOINT
    device_name = os.environ.get("CIMT_CAD_DEVICE", "cpu").strip()
    require_trained = os.environ.get("CIMT_CAD_REQUIRE_TRAINED", "1").strip() == "1"
    checkpoint_path = _local_path(checkpoint_value)
    if not checkpoint_path.is_file():
        if checkpoint_path != _local_path(DEFAULT_CHECKPOINT):
            # Um caminho personalizado incorreto não deve trocar o modelo silenciosamente.
            LOGGER.warning("Checkpoint personalizado ausente: %s", checkpoint_path)
            st.error(MODEL_UNAVAILABLE)
            return
        try:
            with st.spinner("Preparing the model for analysis. Please wait…"):
                checkpoint_path = _remote_checkpoint()
        except CADModelError:
            LOGGER.exception("Falha ao disponibilizar o Swin-T publicado no Hugging Face")
            st.error(MODEL_UNAVAILABLE)
            return

    try:
        config = load_config(config_path)
    except FileNotFoundError:
        st.error("The system configuration is unavailable. Please contact the support team.")
        return
    except (OSError, TypeError, ValueError, yaml.YAMLError):
        st.error("The system configuration could not be opened. Please contact the support team.")
        return

    def current_model():
        return _model_resource(
            config_path, config_path.stat().st_mtime_ns,
            checkpoint_path, checkpoint_path.stat().st_mtime_ns,
            device_name, require_trained,
        )

    # Na implantação, confirme o modelo antes de solicitar imagens do paciente.
    prepared_model = None
    if require_trained:
        try:
            prepared_model = current_model()
        except (CADModelError, FileNotFoundError) as error:
            LOGGER.exception("Modelo indisponível (%s): %s", checkpoint_path, error)
            st.error(MODEL_UNAVAILABLE)
            return

    with st.form("cad_form", border=False):
        with st.container(border=True, key="arteria_patient"):
            # PT: Dados do paciente; Nome do paciente; Idade; Gênero.
            st.subheader("Patient information", anchor=False)
            patient_name = st.text_input(
                "Patient name", max_chars=120,
                placeholder="Enter the patient's name",
                help="Used only in the PDF. The name is not sent to the model or stored in a history.",
            )
            col_age, col_gender = st.columns(2)
            with col_age:
                age = st.number_input(
                    "Age (years)", min_value=0, value=None, step=1,
                    placeholder="Enter the patient's age",
                )
            with col_gender:
                gender = st.selectbox(
                    "Sex", options=["Female", "Male"], index=None,
                    placeholder="Select an option",
                )
        with st.container(border=True, key="arteria_uploads"):
            st.subheader("Bilateral fundus photographs", anchor=False)
            st.caption(
                "Upload two unprocessed images from the same patient. "
                "JPEG or PNG, up to 12 MB and 16 megapixels per image."
            )
            col_left, col_right = st.columns(2)
            with col_left:
                left = st.file_uploader("Left eye (OS)", type=["jpg", "jpeg", "png"], key="oe")
            with col_right:
                right = st.file_uploader("Right eye (OD)", type=["jpg", "jpeg", "png"], key="od")
        submitted = st.form_submit_button("Run analysis", type="primary", width="stretch")
    st.caption("Patient information, images and results are not stored in a history. The downloaded PDF contains personal information.")

    if not submitted:
        return
    patient_name = " ".join(patient_name.split())
    if not patient_name:
        st.error("Enter the patient's name to identify the report.")
        return
    if right is None or left is None:
        st.error("Upload one image for each eye before proceeding.")
        return
    gender_code = {"Female": 0, "Male": 1}.get(gender)
    try:
        with st.spinner("Analyzing the images…"):
            case = prepare_case(config, right.getvalue(), left.getvalue(), age, gender_code)
            predictor = prepared_model if prepared_model is not None else current_model()
            score = predictor.positive_score(case)
    except CADInputError as error:
        st.error(str(error))
        return
    except (CADModelError, FileNotFoundError) as error:
        LOGGER.exception("Modelo indisponível (%s): %s", checkpoint_path, error)
        st.error(MODEL_UNAVAILABLE)
        return

    with st.container(border=True, key="arteria_viewers"):
        st.subheader("Images used in the analysis", anchor=False)
        col_left, col_right = st.columns(2)
        with col_right:
            st.image(case.right_preview, caption="Right eye (OD)", width="stretch")
        with col_left:
            st.image(case.left_preview, caption="Left eye (OS)", width="stretch")

    with st.container(border=True, key="arteria_result"):
        st.subheader("Analysis result", anchor=False)
        #if not predictor.weights_trained:
            #st.warning(UNTRAINED_NOTE)
        if not config["data"]["age_min"] <= age <= config["data"]["age_max"]:
            st.info(
                "The patient's age is outside the training range. "
                "The model's performance at this age has not been verified."
            )
        st.html(_result_html(score, weights_trained=predictor.weights_trained))
        st.caption(f"{PROFESSIONAL_NOTE} {SCORE_NOTE}")

        report = build_analysis_pdf(
            case.right_preview,
            case.left_preview,
            model_tag=predictor.model_tag,
            strategy=predictor.strategy,
            score=score,
            weights_trained=predictor.weights_trained,
            logo_path=LOGO_PURPLE,
            patient_name=patient_name,
            patient_age=age,
            patient_gender=gender,
        )
        st.download_button(
            "Download PDF report",
            data=report,
            file_name="arteria-analise.pdf",
            mime="application/pdf",
            icon=":material/download:",
            on_click="ignore",
        )


if __name__ == "__main__":
    main()
