from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

@dataclass(frozen=True)
class PatientRecord:
    """Representação única de um paciente e seu par bilateral de imagens."""
    patient_id: str
    gender: int
    thickness: float
    label: int
    true_age: int
    age: float
    right_eye: str
    left_eye: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

def load_records(metadata_path: str | Path) -> list[PatientRecord]:
    """Converte o JSON original em uma lista tipada e mais fácil de validar."""
    with Path(metadata_path).open(encoding="utf-8") as stream:
        raw = json.load(stream)
    records = []
    for patient_id, item in raw.items():
        records.append(
            PatientRecord(
                patient_id=str(patient_id),
                gender=int(item["gender"]),
                thickness=float(item["thickness"]),
                label=int(item["label"]),
                true_age=int(item["True_age"]),
                age=float(item["age"]),
                right_eye=item["right_eye"],
                left_eye=item["left_eye"],
            )
        )
    return records

def validate_records(
    records: Iterable[PatientRecord], image_dir: str | Path, cimt_threshold: float = 0.9
) -> dict[str, Any]:
    """Verifica IDs, arquivos, categorias e coerência CIMT/rótulo."""
    image_dir = Path(image_dir)
    records = list(records)
    errors: list[str] = []
    ids: set[str] = set()
    labels = {0: 0, 1: 0}
    genders = {0: 0, 1: 0}
    for record in records:
        if record.patient_id in ids:
            errors.append(f"ID duplicado: {record.patient_id}")
        ids.add(record.patient_id)
        if record.label not in labels:
            errors.append(f"Rotulo invalido em {record.patient_id}: {record.label}")
        else:
            labels[record.label] += 1
        if record.gender not in genders:
            errors.append(f"Genero invalido em {record.patient_id}: {record.gender}")
        else:
            genders[record.gender] += 1
        expected_label = int(record.thickness >= cimt_threshold)
        if expected_label != record.label:
            errors.append(f"CIMT/rotulo inconsistente em {record.patient_id}")
        for filename in (record.right_eye, record.left_eye):
            if not (image_dir / filename).is_file():
                errors.append(f"Imagem ausente: {filename}")
    return {
        "valid": not errors,
        "patients": len(records),
        "images_expected": len(records) * 2,
        "class_counts": labels,
        "gender_counts": genders,
        "errors": errors,
    }
