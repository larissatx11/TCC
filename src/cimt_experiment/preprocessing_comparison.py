"""Comparação pareada de pré-processamentos sem consultar o teste externo."""

from __future__ import annotations

import csv
from pathlib import Path
from time import perf_counter
from typing import Any

import torch

from .config import model_config, resolve_path
from .data import PatientRecord
from .splits import load_splits
from .training import _fit_candidate, _records_for_ids

RESULT_FIELDS = [
    "pipeline",
    "clahe_mode",
    "repeat_index",
    "fold_index",
    "seed",
    "model_tag",
    "strategy",
    "use_demographics",
    "learning_rate",
    "batch_size",
    "weight_decay",
    "best_epoch",
    "validation_loss",
    "validation_auc",
    "validation_accuracy",
    "validation_precision",
    "validation_sensitivity",
    "validation_specificity",
    "validation_f1_score",
]

def run_preprocessing_comparison(
    config: dict[str, Any],
    records: list[PatientRecord],
    pipelines: dict[str, dict[str, Any]],
    hyperparameters: dict[str, Any],
    result_path: str | Path,
    model_tag: str = "mobilenetv3_small",
    strategy: str = "partial",
    max_splits: int | None = None,
    log_epochs: bool = False,
) -> Path:
    """Treina todos os pipelines nas mesmas partições de treino/validação.

    O conjunto test presente no arquivo de splits não é carregado aqui. O
    objetivo desta etapa é escolher o pré-processamento antes do experimento
    principal, preservando o teste externo para a comparação final dos modelos.

    O CSV é atualizado depois de cada pipeline/fold. Ao executar novamente, os
    trabalhos já concluídos para o mesmo modelo e estratégia são ignorados,
    permitindo acrescentar arquiteturas ao mesmo CSV e retomar interrupções.
    """
    result_path = Path(result_path)
    if not result_path.is_absolute():
        result_path = Path(config["_root"]) / result_path
    result_path.parent.mkdir(parents=True, exist_ok=True)

    if config["architecture"].get("use_demographics", True):
        raise ValueError(
            "A comparação de pré-processamentos deve usar somente OD e OE. "
            "Defina architecture.use_demographics=False."
        )

    splits = load_splits(resolve_path(config, "splits"), records)
    if max_splits is not None:
        splits = splits[:max_splits]
    record_map = {record.patient_id: record for record in records}
    settings = model_config(config, model_tag)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    completed = _completed_jobs(result_path)
    selected_identities = {
        (pipeline_name, split["repeat"], split["fold"], model_tag, strategy)
        for split in splits
        for pipeline_name in pipelines
    }
    # Estes valores são calculados a partir dos splits realmente selecionados.
    # Assim, os logs continuam corretos tanto no teste rápido quanto no
    # protocolo de uma repetição com 10 folds.
    selected_repeats = sorted({split["repeat"] for split in splits})
    repeat_position = {
        repeat_index: position
        for position, repeat_index in enumerate(selected_repeats, start=1)
    }
    folds_per_repeat = {
        repeat_index: sum(split["repeat"] == repeat_index for split in splits)
        for repeat_index in selected_repeats
    }
    completed_in_run = len(completed & selected_identities)
    total_jobs = len(selected_identities)
    durations: list[float] = []

    print(
        f"Dispositivo={device} | {len(pipelines)} pipelines | "
        f"{len(splits)} folds | hiperparâmetros fixos={hyperparameters}",
        flush=True,
    )
    for split in splits:
        train_records = _records_for_ids(record_map, split["train"])
        validation_records = _records_for_ids(record_map, split["validation"])

        # A semente não depende do pipeline. Portanto, inicialização da MLP,
        # ordem dos lotes e sorteios do augmentation são pareados no mesmo fold.
        fold_seed = (
            config["project"]["seed"]
            + split["repeat"] * 10_000
            + split["fold"] * 100
        )
        for pipeline_name, pipeline in pipelines.items():
            # O modelo e a estratégia fazem parte da identidade. Sem eles, um
            # fold salvo pela MobileNet, por exemplo, impediria indevidamente
            # que o mesmo pipeline/fold fosse executado com ResNet ou ViT.
            identity = (
                pipeline_name,
                split["repeat"],
                split["fold"],
                model_tag,
                strategy,
            )
            if identity in completed:
                print(
                    f"[já concluído] {model_tag}:{strategy} | {pipeline_name} | "
                    f"repetição={split['repeat'] + 1} fold={split['fold'] + 1}",
                    flush=True,
                )
                continue

            image_dir = Path(pipeline["image_dir"])
            if not image_dir.is_absolute():
                image_dir = Path(config["_root"]) / image_dir
            print(
                f"\n[{completed_in_run + 1}/{total_jobs}] {model_tag}:{strategy} | "
                f"{pipeline_name} | "
                f"repetição={repeat_position[split['repeat']]}/{len(selected_repeats)}, "
                f"fold={split['fold'] + 1}/{folds_per_repeat[split['repeat']]}",
                flush=True,
            )
            job_started = perf_counter()
            previous_epoch_finished = job_started

            def epoch_logger(
                epoch: int,
                train_loss: float,
                validation_loss: float,
                validation_auc: float,
                improved: bool,
            ) -> None:
                nonlocal previous_epoch_finished
                now = perf_counter()
                epoch_seconds = now - previous_epoch_finished
                previous_epoch_finished = now
                marker = " *" if improved else ""
                print(
                    f"  época {epoch:02d} | treino={train_loss:.4f} | "
                    f"val={validation_loss:.4f} | AUC={validation_auc:.4f} | "
                    f"{epoch_seconds / 60:.1f} min{marker}",
                    flush=True,
                )

            state, metrics = _fit_candidate(
                settings,
                strategy,
                train_records,
                validation_records,
                image_dir,
                config,
                hyperparameters,
                device,
                fold_seed,
                epoch_logger if log_epochs else None,
            )
            row = {
                "pipeline": pipeline_name,
                "clahe_mode": pipeline["clahe_mode"],
                "repeat_index": split["repeat"],
                "fold_index": split["fold"],
                "seed": fold_seed,
                "model_tag": model_tag,
                "strategy": strategy,
                "use_demographics": False,
                **hyperparameters,
                **metrics,
            }
            _append_result(result_path, row)
            completed.add(identity)
            completed_in_run += 1
            duration = perf_counter() - job_started
            durations.append(duration)
            remaining = total_jobs - completed_in_run
            eta_hours = remaining * (sum(durations) / len(durations)) / 3600
            print(
                f"  melhor época={metrics['best_epoch']} | "
                f"AUC validação={metrics['validation_auc']:.4f} | "
                f"sensibilidade={metrics['validation_sensitivity']:.4f} | "
                f"duração={duration / 60:.1f} min | estimativa restante={eta_hours:.1f} h",
                flush=True,
            )
            # Os pesos servem apenas para produzir a métrica de validação e não
            # precisam ocupar memória depois que a linha foi salva.
            del state
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return result_path.resolve()

def _completed_jobs(path: Path) -> set[tuple[str, int, int, str, str]]:
    """Lê as combinações concluídas que identificam unicamente um treino."""
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return {
            (
                row["pipeline"],
                int(row["repeat_index"]),
                int(row["fold_index"]),
                row["model_tag"],
                row["strategy"],
            )
            for row in csv.DictReader(stream)
        }

def _append_result(path: Path, row: dict[str, Any]) -> None:
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=RESULT_FIELDS, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)