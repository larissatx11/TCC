"""Cria o checkpoint inicial da Arteria sem treinar ou baixar pesos."""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path
from typing import Any

from .cad_inference import INITIAL_CHECKPOINT, INITIAL_MODEL
from .config import load_config, model_config


def write_initial_checkpoint(config: dict[str, Any], output: Path) -> Path:
    import torch

    from .models import build_model
    from .preprocessing import preprocessing_settings

    if output.exists():
        raise FileExistsError(f"O checkpoint já existe: {output}")
    settings = model_config(config, INITIAL_MODEL)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(config["project"]["seed"]))
        model = build_model(settings, pretrained=False)

    payload = {
        "model_state": model.state_dict(),
        "model_settings": settings,
        "strategy": None,
        "weights_trained": False,
        "preprocessing_settings": preprocessing_settings(config),
        **{key: config["data"][key] for key in ("image_size", "age_min", "age_max")},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    # O modo exclusivo impede sobrescrever um checkpoint fornecido pelo usuário.
    with output.open("xb") as stream:
        torch.save(payload, stream)
    return output


def _verify_checkpoint(config: dict[str, Any], checkpoint: Path) -> None:
    import torch
    from PIL import Image

    from .cad_inference import cimt_class_label, load_predictor, prepare_case

    def image_bytes(color: tuple[int, int, int]) -> bytes:
        stream = BytesIO()
        Image.new("RGB", (96, 96), color).save(stream, format="PNG")
        return stream.getvalue()

    torch.set_num_threads(1)
    case = prepare_case(
        config, image_bytes((120, 61, 30)), image_bytes((110, 69, 42)),
        age=config["data"]["age_min"], gender=0,
    )
    predictor = load_predictor(config, checkpoint)
    score = predictor.positive_score(case)
    if predictor.weights_trained:
        raise RuntimeError("O checkpoint inicial deve estar marcado como não treinado.")
    print(f"Inferência em imagens simuladas: {cimt_class_label(score)} | escore={score:.6f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--output", type=Path, default=INITIAL_CHECKPOINT)
    parser.add_argument("--verify", action="store_true", help="Executa uma inferência em CPU.")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        output = write_initial_checkpoint(config, args.output)
    except FileExistsError as error:
        parser.error(str(error))
    print(f"Checkpoint com pesos não treinados criado: {output}")
    if args.verify:
        _verify_checkpoint(config, output)


if __name__ == "__main__":
    main()
