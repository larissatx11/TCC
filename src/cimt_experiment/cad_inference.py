"""Inferência bilateral para o CAD, independente da interface e do treinamento."""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image

if TYPE_CHECKING:
    import torch


INITIAL_MODEL = "mobilenetv3_small"
INITIAL_CHECKPOINT = Path("apps/cad/weights/arteria_inicial.pt")
CLASSIFICATION_THRESHOLD = 0.5
MAX_IMAGE_BYTES = 12 * 1024**2
MAX_IMAGE_PIXELS = 16_000_000


class CADInputError(ValueError):
    """Dados fornecidos no formulário estão ausentes ou não podem ser processados."""


class CADModelError(RuntimeError):
    """Não foi possível carregar ou usar o modelo configurado."""


def cimt_class_label(score: float) -> str:
    if not 0 <= score <= 1:
        raise ValueError("The score must be between 0 and 1.")
    # PT: CIMT espessada / CIMT não espessada.
    return "Thickened CIMT" if score >= CLASSIFICATION_THRESHOLD else "Non-thickened CIMT"


def _resolve_device(device_name: str) -> torch.device:
    import torch

    try:
        device = torch.device(device_name)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise CADModelError("Dispositivo inválido no CAD. Use cpu ou cuda:0.") from exc

    if device.type == "cpu":
        return torch.device("cpu")
    if device.type != "cuda":
        raise CADModelError("O CAD aceita apenas CPU ou CUDA.")
    index = 0 if device.index is None else device.index
    if not torch.cuda.is_available() or index >= torch.cuda.device_count():
        raise CADModelError(
            f"A GPU cuda:{index} não está disponível. Confira se o CUDA está acessível "
            "no ambiente do CAD ou execute o serviço em CPU."
        )
    return torch.device("cuda", index)


@dataclass(frozen=True)
class PreparedCase:
    right_preview: Image.Image
    left_preview: Image.Image
    right: torch.Tensor
    left: torch.Tensor
    demographics: torch.Tensor


def _decode_image(data: bytes, eye: str) -> Image.Image:
    if not data:
        raise CADInputError(f"Upload an image for the {eye}.")
    if len(data) > MAX_IMAGE_BYTES:
        raise CADInputError(f"The {eye} image exceeds the 12 MB limit.")
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as source:
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise CADInputError(f"The {eye} image exceeds 16 megapixels.")
            if getattr(source, "n_frames", 1) != 1:
                raise CADInputError(f"The {eye} image must contain a single frame.")
            return source.convert("RGB")
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise CADInputError(
            f"Could not read the {eye} image. Upload a valid JPEG or PNG."
        ) from exc


def prepare_case(
    config: dict[str, Any],
    right_bytes: bytes,
    left_bytes: bytes,
    age: float | None,
    gender: int | None,
) -> PreparedCase:
    """Prepara um paciente com a mesma codificação usada no treino."""
    age_min = int(config["data"]["age_min"])
    age_max = int(config["data"]["age_max"])
    if age is None or not math.isfinite(age) or age < 0:
        raise CADInputError("Enter a valid age greater than or equal to zero.")
    if gender not in (0, 1):
        raise CADInputError("Select one of the sex categories used in the study.")
    if right_bytes and right_bytes == left_bytes:
        raise CADInputError("The two images are identical. Check that you uploaded one for each eye.")
    # PT: olho esquerdo (OE); olho direito (OD).
    left_source = _decode_image(left_bytes, "left eye (OS)")
    right_source = _decode_image(right_bytes, "right eye (OD)")
    
    import torch

    from .dataset import build_transform
    from .preprocessing import preprocess_pil, preprocessing_settings

    settings = preprocessing_settings(config)
    right_image = preprocess_pil(right_source, settings)
    left_image = preprocess_pil(left_source, settings)
    transform = build_transform(config, training=False)
    # Os limites do treino definem a escala, não restringem a idade informada.
    normalized_age = (age - age_min) / (age_max - age_min)
    demographics = torch.tensor([[normalized_age, 1 - gender, gender]], dtype=torch.float32)
    return PreparedCase(
        right_preview=right_image,
        left_preview=left_image,
        right=transform(right_image).unsqueeze(0),
        left=transform(left_image).unsqueeze(0),
        demographics=demographics,
    )


@dataclass(frozen=True)
class CADPredictor:
    model: torch.nn.Module
    model_tag: str
    device: torch.device
    weights_trained: bool
    strategy: str | None = None

    def positive_score(self, case: PreparedCase) -> float:
        """Devolve o escore softmax da classe positiva, não uma probabilidade calibrada."""
        import torch

        with torch.inference_mode():
            try:
                logits = self.model(
                    case.right.to(self.device),
                    case.left.to(self.device),
                    case.demographics.to(self.device),
                )
            except torch.cuda.OutOfMemoryError as exc:
                raise CADModelError(
                    "A GPU ficou sem memória para a inferência. Libere a GPU ou use CPU."
                ) from exc
            if logits.shape != (1, 2) or not torch.isfinite(logits).all().item():
                raise CADModelError("O modelo não retornou uma saída binária válida.")
            return float(torch.softmax(logits, dim=1)[0, 1].item())


def load_predictor(
    config: dict[str, Any], checkpoint: Path, *, device_name: str = "cpu",
    require_trained: bool = False,
) -> CADPredictor:
    """Carrega um checkpoint confiável, inicial ou treinado, em CPU ou CUDA."""
    import torch

    from .models import build_model
    from .preprocessing import preprocessing_settings

    device = _resolve_device(device_name)
    try:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except (OSError, EOFError, ValueError, RuntimeError, pickle.UnpicklingError) as exc:
        raise CADModelError("Não foi possível abrir o checkpoint configurado.") from exc

    if not isinstance(payload, dict):
        raise CADModelError("O arquivo não é um checkpoint do projeto.")
    settings = payload.get("model_settings")
    state = payload.get("model_state")
    strategy = payload.get("strategy")
    # Checkpoints anteriores de train-final não registravam este campo.
    weights_trained = payload.get("weights_trained", True)
    if (
        not isinstance(settings, dict)
        or not isinstance(settings.get("tag"), str)
        or not isinstance(state, dict)
        or not state
        or not isinstance(weights_trained, bool)
        or (weights_trained and strategy not in ("full", "partial"))
        or (not weights_trained and strategy is not None)
    ):
        raise CADModelError("O checkpoint deve ter o formato gerado pelo projeto.")
    if require_trained and not weights_trained:
        raise CADModelError("A implantação exige um modelo treinado.")
    for key in ("image_size", "age_min", "age_max"):
        if payload.get(key) != config["data"][key]:
            raise CADModelError(f"O campo {key} do checkpoint difere do YAML configurado.")
    if (
        "preprocessing_settings" in payload
        and payload["preprocessing_settings"] != preprocessing_settings(config)
    ):
        raise CADModelError("O pré-processamento do checkpoint difere do YAML configurado.")

    try:
        # A criação da arquitetura (antes do carregamento) não altera o gerador da aplicação.
        with torch.random.fork_rng(devices=[]):
            model = build_model(settings, pretrained=False)
        model.load_state_dict(state, strict=True)
        model = model.to(device=device, dtype=torch.float32).eval()
        model.requires_grad_(False)
    except torch.cuda.OutOfMemoryError as exc:
        raise CADModelError(
            "A GPU ficou sem memória para carregar o modelo. Libere a GPU ou use CPU."
        ) from exc
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise CADModelError("Não foi possível construir o modelo com a configuração informada.") from exc
    return CADPredictor(
        model=model, model_tag=settings["tag"], device=device,
        weights_trained=weights_trained, strategy=strategy,
    )
