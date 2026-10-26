from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .data import PatientRecord

def create_repeated_splits(
    records: list[PatientRecord],
    n_splits: int = 10,
    n_repeats: int = 3,
    validation_fraction: float = 0.2,
    seeds: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Cria as particoes externas e o holdout interno de cada fold.

    Cada elemento de records representa um paciente completo, contendo
    simultaneamente OD e OE. Assim, o ID do paciente e a unidade indivisivel
    da separacao e nunca uma imagem isolada.
    """
    if len(records) < n_splits:
        raise ValueError("Numero de pacientes menor que o numero de folds.")
    seeds = seeds or [42 + repeat for repeat in range(n_repeats)]
    if len(seeds) < n_repeats:
        raise ValueError("Forneca ao menos uma semente por repeticao.")
    patient_ids = np.array([r.patient_id for r in records])
    labels = np.array([r.label for r in records])
    output: list[dict[str, Any]] = []

    # VISÃO GERAL:
    # - repeat=0 usa seeds[0] e cria os folds 0..9;
    # - repeat=1 usa seeds[1] e cria outra separacao nos folds 0..9;
    # - repeat=2 usa seeds[2] e cria outra separacao nos folds 0..9.
    # Isso resulta em 30 itens no arquivo, identificados por (repeat, fold).
    for repeat in range(n_repeats):
        # Uma semente independente produz um novo conjunto de dez folds em
        # cada repeticao. As mesmas sementes devem ser reutilizadas em todos
        # os experimentos que serao comparados estatisticamente.
        rng = np.random.default_rng(seeds[repeat])
        fold_indices: list[list[int]] = [[] for _ in range(n_splits)]
        for label in sorted(np.unique(labels)):
            # Divide cada classe separadamente e depois combina os blocos.
            # Isso preserva aproximadamente a proporcao 29,2% / 70,8%.
            class_indices = np.flatnonzero(labels == label)
            rng.shuffle(class_indices)
            for fold, chunk in enumerate(np.array_split(class_indices, n_splits)):
                fold_indices[fold].extend(chunk.tolist())
        for fold, test_values in enumerate(fold_indices):
            # O fold externo e o teste isolado. Ele nao participa da busca
            # de hiperparametros nem da parada antecipada.
            # Dentro de uma mesma repeticao, cada paciente aparece no teste
            # exatamente uma vez ao longo dos dez folds. Na repeticao seguinte,
            # a semente muda e o paciente pode ficar junto de pacientes diferentes.
            test_idx = np.array(sorted(test_values), dtype=int)
            remaining = np.setdiff1d(np.arange(len(records)), test_idx)
            validation_values: list[int] = []
            inner_rng = np.random.default_rng(seeds[repeat] + fold + 1)
            for label in sorted(np.unique(labels)):
                # O holdout interno tambem e estratificado. Cerca de 20% dos
                # 90% restantes vira validacao; o restante vira treino.
                class_remaining = remaining[labels[remaining] == label].copy()
                inner_rng.shuffle(class_remaining)
                count = max(1, round(len(class_remaining) * validation_fraction))
                validation_values.extend(class_remaining[:count].tolist())
            validation_idx = np.array(sorted(validation_values), dtype=int)
            train_idx = np.setdiff1d(remaining, validation_idx)
            output.append(
                {
                    "repeat": repeat,
                    "fold": fold,
                    "seed": seeds[repeat],
                    "train": patient_ids[train_idx].tolist(),
                    "validation": patient_ids[validation_idx].tolist(),
                    "test": patient_ids[test_idx].tolist(),
                }
            )
    return output

def validate_splits(splits: list[dict[str, Any]], all_patient_ids: set[str]) -> None:
    """Falha imediatamente se houver vazamento ou paciente nao particionado."""
    identities: set[tuple[int, int]] = set()
    for item in splits:
        identity = (item["repeat"], item["fold"])
        if identity in identities:
            raise ValueError(f"Particao duplicada: repeticao {identity[0]}, fold {identity[1]}.")
        identities.add(identity)
        train, validation, test = map(set, (item["train"], item["validation"], item["test"]))
        if train & validation or train & test or validation & test:
            raise ValueError(f"Vazamento detectado na repeticao {item['repeat']}, fold {item['fold']}.")
        if train | validation | test != all_patient_ids:
            raise ValueError(f"Particao incompleta na repeticao {item['repeat']}, fold {item['fold']}.")

def records_fingerprint(records: list[PatientRecord]) -> str:
    """Hash estavel dos pares paciente/rotulo usados para criar os splits."""
    canonical = "\n".join(
        f"{record.patient_id}:{record.label}" for record in sorted(records, key=lambda r: r.patient_id)
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

def save_splits(
    splits: list[dict[str, Any]],
    path: str | Path,
    records: list[PatientRecord],
    cv_settings: dict[str, Any],
) -> None:
    """Salva IDs e um manifesto que permite detectar particoes obsoletas."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = {label: sum(record.label == label for record in records) for label in (0, 1)}
    payload = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "patient_count": len(records),
            "class_counts": labels,
            "patient_label_sha256": records_fingerprint(records),
        },
        "cross_validation": cv_settings,
        "splits": splits,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

def load_splits(
    path: str | Path, records: list[PatientRecord] | None = None
) -> list[dict[str, Any]]:
    """Carrega os splits e, quando possivel, confere o hash do dataset atual."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, list):
        raise ValueError(
            "Arquivo de splits no formato antigo. Execute novamente o comando make-splits."
        )
    if payload.get("schema_version") != 1:
        raise ValueError("Versao do arquivo de splits nao suportada.")
    if records is not None:
        expected = payload["dataset"]["patient_label_sha256"]
        current = records_fingerprint(records)
        if current != expected:
            raise ValueError(
                "Os pacientes ou rotulos mudaram desde a criacao dos splits. "
                "Gere as particoes novamente antes de treinar."
            )
    return payload["splits"]