from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .data import PatientRecord

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def build_transform(config: dict, training: bool) -> Callable:
    """Monta transformacoes diferentes para treino e avaliacao.

    Validação e teste recebem apenas conversão para tensor e
    normalizacao ImageNet. Isso evita contaminar as metricas com augmentation.
    """
    operations: list[Callable] = []
    if training:
        augmentation = config["augmentation"]
        # OD e OE passam pela mesma regra, mas os valores aleatorios sao
        # sorteados de forma independente para cada imagem.
        operations.extend(
            [
                transforms.RandomHorizontalFlip(
                    p=augmentation["horizontal_flip_probability"]
                ),
                transforms.RandomRotation(augmentation["rotation_degrees"]),
                transforms.ColorJitter(
                    brightness=augmentation["brightness"],
                    contrast=augmentation["contrast"],
                    saturation=augmentation["saturation"],
                    hue=augmentation["hue"],
                ),
            ]
        )
    operations.extend([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return transforms.Compose(operations)

class BilateralFundusDataset(Dataset):
    """Uma amostra corresponde a um paciente, nunca a um olho isolado."""
    def __init__(
        self,
        records: list[PatientRecord],
        image_dir: str | Path,
        transform: Callable,
    ) -> None:
        self.records = records
        self.image_dir = Path(image_dir)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        # As imagens desta pasta ja passaram por crop/CLAHE/resize. Aqui sao
        # feitas somente as transformacoes online definidas acima.
        with Image.open(self.image_dir / record.right_eye) as image:
            right = self.transform(image.convert("RGB"))
        with Image.open(self.image_dir / record.left_eye) as image:
            left = self.transform(image.convert("RGB"))
        metadata = torch.tensor(
            [record.age, 1.0 - record.gender, float(record.gender)], dtype=torch.float32
        )
        return {
            "right": right,
            "left": left,
            "metadata": metadata,
            "label": torch.tensor(record.label, dtype=torch.long),
            "patient_id": record.patient_id,
        }