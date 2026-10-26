from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from PIL import Image

from .data import PatientRecord

def crop_fundus(image: np.ndarray, threshold: int = 10, margin: float = 0.01) -> np.ndarray:
    """Recorta a caixa do maior campo retiniano e preserva uma pequena margem."""
    # Pixels quase pretos representam a borda externa, e nao estruturas da retina.
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        # Uma imagem sem contorno nao deve derrubar um lote inteiro. Ela segue
        # sem recorte e pode ser identificada posteriormente na inspecao visual.
        return image
    x, y, width, height = cv2.boundingRect(max(contours, key=cv2.contourArea))
    padding = round(min(width, height) * margin)
    x1, y1 = max(0, x - padding), max(0, y - padding)
    x2 = min(image.shape[1], x + width + padding)
    y2 = min(image.shape[0], y + height + padding)
    return image[y1:y2, x1:x2]

def enhance_green_channel(
    image: np.ndarray, clip_limit: float = 2.0, tile_grid: tuple[int, int] = (8, 8)
) -> np.ndarray:
    """Aplica CLAHE somente no verde, mantendo os canais vermelho e azul."""
    red, green, blue = cv2.split(image)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return cv2.merge((red, clahe.apply(green), blue))

def enhance_rgb_channels(
    image: np.ndarray, clip_limit: float = 2.0, tile_grid: tuple[int, int] = (8, 8)
) -> np.ndarray:
    """Aplica o mesmo CLAHE separadamente em R, G e B.

    Processar cada canal separadamente preserva as três dimensões da imagem,
    mas pode alterar mais as cores do que o CLAHE exclusivo no verde. Essa é
    justamente a hipótese avaliada no notebook de comparação.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return cv2.merge(tuple(clahe.apply(channel) for channel in cv2.split(image)))

def preprocess_array(image: np.ndarray, settings: dict[str, Any]) -> np.ndarray:
    """Pipeline offline configurável: recorte, contraste e resize bilinear.

    clahe_mode aceita none, green ou rgb. A ausência dessa
    chave usa rgb, o pipeline C escolhido na comparação de pré-processamento.
    """
    image = crop_fundus(image, settings["threshold"], settings["crop_margin"])
    clahe_mode = settings.get("clahe_mode", "rgb")
    if clahe_mode == "green":
        image = enhance_green_channel(
            image,
            settings["clahe_clip_limit"],
            tuple(settings["clahe_tile_grid"]),
        )
    elif clahe_mode == "rgb":
        image = enhance_rgb_channels(
            image,
            settings["clahe_clip_limit"],
            tuple(settings["clahe_tile_grid"]),
        )
    elif clahe_mode != "none":
        raise ValueError("clahe_mode deve ser: none, green ou rgb.")
    size = int(settings["image_size"])
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)

def preprocess_pil(image: Image.Image, settings: dict[str, Any]) -> Image.Image:
    """Adaptador para aplicar o mesmo processamento a uma imagem PIL."""
    output = preprocess_array(np.asarray(image.convert("RGB")), settings)
    return Image.fromarray(output)

def preprocessing_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Reúne os parâmetros que produzem as imagens do pipeline selecionado.

    O valor padrão mantém o pipeline C mesmo ao carregar uma configuração antiga
    que ainda não possua clahe_mode. No arquivo principal, o modo continua
    explícito para que o experimento seja inteiramente reproduzível.
    """
    # selected_pipeline identifica a variante, mas não altera pixels por si
    # só e, por isso, não entra no manifesto técnico salvo junto aos PNGs.
    keys = (
        "threshold",
        "crop_margin",
        "clahe_mode",
        "clahe_clip_limit",
        "clahe_tile_grid",
    )
    settings = {
        key: config["preprocessing"][key]
        for key in keys
        if key in config["preprocessing"]
    }
    settings["image_size"] = config["data"]["image_size"]
    settings.setdefault("clahe_mode", "rgb")
    return settings

def preprocess_dataset(
    records: Iterable[PatientRecord],
    source_dir: str | Path,
    destination_dir: str | Path,
    settings: dict[str, Any],
    workers: int = 4,
    overwrite: bool = False,
) -> dict[str, int]:
    """Preprocessa cada arquivo uma unica vez e registra sua proveniencia.

    O arquivo _preprocessing.json impede reutilizar silenciosamente imagens
    geradas com parâmetros diferentes. O pipeline principal aponta para a pasta
    C (CLAHE RGB); variantes experimentais devem continuar em pastas separadas.
    """
    source_dir, destination_dir = Path(source_dir), Path(destination_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    filenames = sorted({name for r in records for name in (r.right_eye, r.left_eye)})
    manifest_path = destination_dir / "_preprocessing.json"

    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))["settings"]
        if previous != settings and not overwrite:
            raise ValueError(
                "A pasta de destino contem imagens de outro pre-processamento. "
                "Use uma nova pasta em paths.processed_images ou passe --overwrite."
            )
    elif any(destination_dir.glob("*.png")) and not overwrite:
        raise ValueError(
            "A pasta contem PNGs sem manifesto de pre-processamento. "
            "Confirme a origem e use --overwrite, ou escolha uma nova pasta."
        )

    def process(filename: str) -> str:
        destination = destination_dir / filename
        if destination.exists() and not overwrite:
            return "skipped"
        with Image.open(source_dir / filename) as image:
            processed = preprocess_pil(image, settings)
            processed.save(destination, format="PNG", optimize=True)
        return "processed"

    counters = {"processed": 0, "skipped": 0}
    # OpenCV libera a GIL nas operacoes pesadas; threads evitam o custo de
    # iniciar milhares de processos, inclusive no Windows.
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        for result in executor.map(process, filenames):
            counters[result] += 1
    manifest = {
        "schema_version": 1,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_directory": str(source_dir.resolve()),
        "expected_images": len(filenames),
        "settings": settings,
        "result": counters,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return counters