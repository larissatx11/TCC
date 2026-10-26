from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]

# As variantes avaliadas no notebook de comparação ficam registradas aqui.
# Alterar ``preprocessing.selected_pipeline`` no YAML (ou passar um nome para
# ``select_preprocessing_pipeline``) atualiza simultaneamente a pasta e o modo
# de CLAHE, evitando combinações incoerentes entre código e imagens em disco.
PREPROCESSING_PIPELINES = {
    "A_resize": {
        "clahe_mode": "none",
        "processed_images": "data/processed/preprocessing_comparison/A_resize",
    },
    "B_clahe_green": {
        "clahe_mode": "green",
        "processed_images": "data/processed/preprocessing_comparison/B_clahe_green",
    },
    "C_clahe_rgb": {
        "clahe_mode": "rgb",
        "processed_images": "data/processed/preprocessing_comparison/C_clahe_rgb",
    },
}

def load_config(path: str | Path = ROOT / "config.yaml") -> dict[str, Any]:
    """Carrega o YAML e adiciona caminhos internos usados pelo programa.

    Os campos iniciados por ``_`` nao sao gravados no YAML da execução. Eles existem
    apenas para resolver caminhos relativos durante a execucao.
    """
    config_path = Path(path).resolve()
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    config["_config_path"] = str(config_path)
    config["_root"] = str(config_path.parent)
    return select_preprocessing_pipeline(config)

def select_preprocessing_pipeline(
    config: dict[str, Any], pipeline_name: str | None = None
) -> dict[str, Any]:
    """Seleciona uma variante e sincroniza seu modo CLAHE e sua pasta.

    A função altera o dicionário recebido e também o retorna, facilitando o uso
    em notebooks. Se ``pipeline_name`` for omitido, usa o valor definido no YAML.
    """
    preprocessing = config.setdefault("preprocessing", {})
    selected = pipeline_name or preprocessing.get("selected_pipeline")
    if selected not in PREPROCESSING_PIPELINES:
        available = ", ".join(PREPROCESSING_PIPELINES)
        raise ValueError(
            f"Pipeline de pré-processamento desconhecido: {selected!r}. "
            f"Opções: {available}."
        )
    pipeline = PREPROCESSING_PIPELINES[selected]
    preprocessing["selected_pipeline"] = selected
    preprocessing["clahe_mode"] = pipeline["clahe_mode"]
    config.setdefault("paths", {})["processed_images"] = pipeline["processed_images"]
    return config

def resolve_path(config: dict[str, Any], key: str) -> Path:
    """Converte um caminho da secao ``paths`` em caminho absoluto."""
    path = Path(config["paths"][key])
    if not path.is_absolute():
        path = Path(config["_root"]) / path
    return path.resolve()

def ensure_output_directories(config: dict[str, Any]) -> None:
    """Cria somente diretorios de saida; nunca cria ou modifica o dataset bruto."""
    for key in ("processed_images", "splits", "resultados", "results"):
        path = resolve_path(config, key)
        (path if key in {"processed_images", "resultados", "results"} else path.parent).mkdir(
            parents=True, exist_ok=True
        )

    # Pesos por fold ficam desativados no experimento principal porque podem
    # ocupar centenas de GB. A pasta só passa a existir se essa opção for
    # explicitamente habilitada; o modelo final continua em resultados/.
    if config.get("storage", {}).get("save_fold_checkpoints", False):
        resolve_path(config, "checkpoints").mkdir(parents=True, exist_ok=True)

def model_config(config: dict[str, Any], tag: str) -> dict[str, Any]:
    """Combina dados do backbone com os tamanhos configuraveis das MLPs."""
    for item in config["models"]:
        if item["tag"] == tag:
            settings = deepcopy(item)
            settings["architecture"] = deepcopy(config["architecture"])
            return settings
    raise ValueError(f"Modelo desconhecido: {tag}")
