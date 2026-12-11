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
MODEL_UNAVAILABLE = "Não foi possível disponibilizar o modelo. Procure a equipe responsável."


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
        '<div class="arteria-brand-line">Inteligência Vascular Retiniana</div></div>'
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
            '<div class="arteria-sidebar-note">Apoio à avaliação profissional<br>'
            'Não substitui o exame diagnóstico.</div>'
        )


def _about() -> None:
    cutoff = f"{CLASSIFICATION_THRESHOLD:.0%}"
    st.title("Sobre o Arteria", anchor=False)
    with st.container(border=True, key="arteria_about"):
        _brand(LOGO_WHITE, variant="hero")

        with st.container(key="arteria_about_content"):
            st.markdown(
                "O Arteria foi desenvolvido em um Trabalho de Conclusão de Curso (TCC) que "
                "investiga se fotografias do fundo dos dois olhos ajudam a identificar pacientes "
                "com espessamento da parede das carótidas. A retina permite observar pequenos "
                "vasos sanguíneos, o que motivou a investigação de uma possível relação entre "
                "os padrões dessas imagens e a medida obtida no ultrassom. O trabalho comparou "
                "diferentes redes neurais e avaliou se acrescentar idade e gênero às imagens "
                "ajudava na classificação."
            )

            st.header("O que é espessamento carotídeo?", anchor=False)
            st.markdown(
                "As carótidas são artérias do pescoço que levam sangue ao cérebro. A espessura "
                "íntima-média carotídea (CIMT, na sigla em inglês) é a medida conjunta das "
                "duas camadas internas da parede da artéria. Essa medida pode ser obtida por "
                "ultrassonografia e estudada como um marcador de saúde vascular. Espessamento "
                "da parede não significa, por si só, presença de placa ou estreitamento da artéria."
            )

            st.header("Quais exames foram usados no estudo?", anchor=False)
            st.markdown(
                "O TCC utilizou a base pública **China-Fundus-CIMT**, que reúne dados de 2.903 "
                "pacientes, com fotografias dos dois olhos, medidas de CIMT e informações de "
                "idade e gênero. Os dois exames tiveram papéis diferentes:\n\n"
                "- **Retinografia:** é a fotografia do fundo do olho, que mostra a retina e "
                "seus vasos. As fotos do olho direito (OD) e do olho esquerdo (OE) foram as "
                "imagens analisadas pelo modelo.\n"
                "- **Ultrassonografia das carótidas:** os laudos forneceram a medida em "
                "milímetros que serviu de referência no treinamento e na avaliação. "
                "No TCC, medidas a partir de **0,9 mm** foram classificadas como espessamento. "
            )

            st.header("Como o Arteria analisa as imagens?", anchor=False)
            st.markdown(
                "Em uma nova análise, o sistema prepara as duas fotografias e usa a mesma "
                "rede neural para extrair informações de cada olho. Depois, reúne as "
                "informações dos dois olhos com a idade e o gênero informados e gera uma "
                "pontuação de 0% a 100%. O sistema não recebe imagens de ultrassom nem mede "
                "a espessura da carótida em milímetros."
            )
            st.markdown(
                f"A partir de **{cutoff}**, o sistema apresenta **indicação de espessamento "
                f"carotídeo**. Abaixo de **{cutoff}**, apresenta **sem indicação de espessamento "
                "carotídeo**, o que não descarta a condição. Esse ponto de corte se aplica à "
                "pontuação do modelo, não à medida do ultrassom. "
                f"{SCORE_NOTE}"
            )

            st.header("Limites e privacidade", anchor=False)
            st.markdown(
                f"{PROFESSIONAL_NOTE} O Arteria não substitui a ultrassonografia nem "
                "a avaliação clínica. O desempenho em outras populações e com outros "
                "equipamentos requer validação externa. Se a tela indicar que o modelo não "
                "foi treinado, a pontuação não deve ser usada na avaliação de pacientes."
            )
            st.markdown(
                "Use apenas imagens autorizadas. O sistema não mantém histórico nem salva "
                "imagens ou resultados. É possível baixar o relatório em PDF ao final da análise."
            )

            st.header("Referências", anchor=False)
            st.markdown(
                "- [Artigo que descreve a base China-Fundus-CIMT](https://doi.org/10.1038/s41597-025-04930-z)\n"
                "- [Recomendações brasileiras sobre ultrassonografia das carótidas e vertebrais]"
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
            page_title="Arteria | Inteligência Vascular Retiniana",
            page_icon=icon.copy(),
            layout="wide",
            initial_sidebar_state="auto",
        )
    st.html(APP_DIR / "theme.css")
    analysis = st.Page(_analysis, title="Nova análise", default=True)
    about = st.Page(_about, title="Sobre", url_path="sobre")
    current = st.navigation([analysis, about], position="hidden")
    _sidebar(analysis, about, current)
    current.run()


def _analysis() -> None:
    st.html('<div class="arteria-kicker">Análise bilateral</div>')
    st.title("Nova análise", anchor=False)
    st.html(
        '<div class="arteria-lead">Avaliação de sinais de espessamento carotídeo '
        'a partir de imagens da retina.</div>'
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
            with st.spinner("Preparando o modelo para análise. Aguarde…"):
                checkpoint_path = _remote_checkpoint()
        except CADModelError:
            LOGGER.exception("Falha ao disponibilizar o Swin-T publicado no Hugging Face")
            st.error(MODEL_UNAVAILABLE)
            return

    try:
        config = load_config(config_path)
    except FileNotFoundError:
        st.error("A configuração do sistema não está disponível. Procure a equipe responsável.")
        return
    except (OSError, TypeError, ValueError, yaml.YAMLError):
        st.error("Não foi possível abrir a configuração do sistema. Procure a equipe responsável.")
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
            st.subheader("Dados do paciente", anchor=False)
            patient_name = st.text_input(
                "Nome do paciente", max_chars=120,
                placeholder="Informe o nome",
                help="Usado apenas no PDF. O nome não é enviado ao modelo nem salvo em histórico.",
            )
            col_age, col_gender = st.columns(2)
            with col_age:
                age = st.number_input(
                    "Idade (anos)", min_value=0, value=None, step=1,
                    placeholder="Informe a idade",
                )
            with col_gender:
                gender = st.selectbox(
                    "Gênero", options=["Feminino", "Masculino"], index=None,
                    placeholder="Selecione uma opção",
                )
        with st.container(border=True, key="arteria_uploads"):
            st.subheader("Retinografias bilaterais", anchor=False)
            st.caption(
                "Envie duas imagens brutas do mesmo paciente. "
                "JPEG ou PNG, até 12 MB e 16 megapixels por imagem."
            )
            col_left, col_right = st.columns(2)
            with col_left:
                left = st.file_uploader("Olho esquerdo (OE)", type=["jpg", "jpeg", "png"], key="oe")
            with col_right:
                right = st.file_uploader("Olho direito (OD)", type=["jpg", "jpeg", "png"], key="od")
        submitted = st.form_submit_button("Realizar análise", type="primary", width="stretch")
    st.caption("Os dados do paciente, as imagens e os resultados não ficam salvos em histórico. O PDF baixado contém informações pessoais.")

    if not submitted:
        return
    patient_name = " ".join(patient_name.split())
    if not patient_name:
        st.error("Informe o nome do paciente para identificar o relatório.")
        return
    if right is None or left is None:
        st.error("Envie uma imagem para cada olho antes de processar.")
        return
    gender_code = {"Feminino": 0, "Masculino": 1}.get(gender)
    try:
        with st.spinner("Analisando as imagens…"):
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
        st.subheader("Imagens usadas na análise", anchor=False)
        col_left, col_right = st.columns(2)
        with col_right:
            st.image(case.right_preview, caption="Olho direito (OD)", width="stretch")
        with col_left:
            st.image(case.left_preview, caption="Olho esquerdo (OE)", width="stretch")

    with st.container(border=True, key="arteria_result"):
        st.subheader("Resultado da análise", anchor=False)
        #if not predictor.weights_trained:
            #st.warning(UNTRAINED_NOTE)
        if not config["data"]["age_min"] <= age <= config["data"]["age_max"]:
            st.info(
                "A idade informada está fora da faixa usada no treinamento. "
                "O desempenho do modelo para essa idade não foi verificado."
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
            "Baixar relatório em PDF",
            data=report,
            file_name="arteria-analise.pdf",
            mime="application/pdf",
            icon=":material/download:",
            on_click="ignore",
        )


if __name__ == "__main__":
    main()