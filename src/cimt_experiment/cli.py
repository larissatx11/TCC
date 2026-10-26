from __future__ import annotations

import argparse
import faulthandler
import json
from copy import deepcopy

from .config import (
    ensure_output_directories,
    load_config,
    resolve_path,
    select_preprocessing_pipeline,
)
from .data import load_records, validate_records
from .preprocessing import preprocess_dataset, preprocessing_settings
from .results import CsvResultStore
from .splits import create_repeated_splits, save_splits, validate_splits
from .statistics import compare_configurations
from .training import run_experiments, train_final_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pipeline China-Fundus-CIMT")
    parser.add_argument("--config", default="config.yaml")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate-data")
    preprocess = commands.add_parser("preprocess")
    preprocess.add_argument("--workers", type=int, default=4)
    preprocess.add_argument("--overwrite", action="store_true")
    commands.add_parser("make-splits")
    train = commands.add_parser("train")
    train.add_argument("--models", nargs="+")
    train.add_argument("--strategies", nargs="+", choices=["full", "partial"])
    train.add_argument("--device")
    train.add_argument(
        "--preprocessing",
        choices=["A_resize", "B_clahe_green", "C_clahe_rgb"],
        help="Sobrescreve preprocessing.selected_pipeline somente nesta execução.",
    )
    train.add_argument(
        "--separate-model-runs",
        action="store_true",
        help="Cria/retoma uma pasta de resultados independente para cada arquitetura.",
    )
    train.add_argument(
        "--force-new-run",
        action="store_true",
        help="Ignora execuções anteriores e inicia tudo novamente.",
    )
    train.add_argument(
        "--reuse-completed-run",
        action="store_true",
        help="Não repete uma arquitetura idêntica que já foi concluída.",
    )
    train.add_argument(
        "--log-level",
        choices=["silent", "fold", "trial", "epoch"],
        default="fold",
    )
    train.add_argument(
        "--no-epoch-progress",
        action="store_true",
        help="Desativa tqdm; útil quando duas GPUs escrevem logs simultaneamente.",
    )
    train.add_argument(
        "--emit-progress-events",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    statistics = commands.add_parser("statistics")
    statistics.add_argument("run_ids", nargs="+")
    final = commands.add_parser("train-final")
    final.add_argument("--model", required=True)
    final.add_argument("--strategy", required=True, choices=["full", "partial"])
    final.add_argument("--learning-rate", required=True, type=float)
    final.add_argument("--batch-size", required=True, type=int)
    final.add_argument("--weight-decay", required=True, type=float)
    final.add_argument("--output", default="resultados/best_model.pt")
    final.add_argument("--device")
    commands.add_parser("list-runs")
    return parser

def main() -> None:
    # Se uma biblioteca nativa (CUDA, Pillow, OpenCV etc.) falhar, imprime as
    # pilhas Python no stderr em vez de retornar apenas um código como -11.
    faulthandler.enable(all_threads=True)
    arguments = build_parser().parse_args()
    config = load_config(arguments.config)
    ensure_output_directories(config)
    records = load_records(resolve_path(config, "metadata"))

    if arguments.command == "validate-data":
        result = validate_records(
            records, resolve_path(config, "raw_images"), config["data"]["cimt_threshold_mm"]
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        raise SystemExit(0 if result["valid"] else 1)
    if arguments.command == "preprocess":
        result = preprocess_dataset(
            records,
            resolve_path(config, "raw_images"),
            resolve_path(config, "processed_images"),
            preprocessing_settings(config),
            workers=arguments.workers,
            overwrite=arguments.overwrite,
        )
        print(json.dumps(result, indent=2))
        return
    if arguments.command == "make-splits":
        cv = config["cross_validation"]
        splits = create_repeated_splits(
            records,
            cv["n_splits"],
            cv["n_repeats"],
            cv["validation_fraction"],
            cv["seeds"],
        )
        validate_splits(splits, {record.patient_id for record in records})
        save_splits(splits, resolve_path(config, "splits"), records, cv)
        print(f"{len(splits)} particoes salvas em {resolve_path(config, 'splits')}")
        return
    if arguments.command == "train":
        if arguments.preprocessing:
            config = select_preprocessing_pipeline(config, arguments.preprocessing)
        selected_models = arguments.models or [item["tag"] for item in config["models"]]

        # Protocolo interno usado pelo notebook de duas GPUs. O marcador permite
        # separar eventos de época das mensagens normais sem criar arquivos de log.
        def progress_event_logger(payload: dict) -> None:
            print("__CIMT_PROGRESS__" + json.dumps(payload, ensure_ascii=False), flush=True)

        event_logger = progress_event_logger if arguments.emit_progress_events else None
        if arguments.separate_model_runs:
            run_ids: dict[str, str] = {}
            for tag in selected_models:
                model_config = deepcopy(config)
                model_config["experiment"]["name"] = f"pipeline_tcc_{tag}"
                model_config["experiment"]["description"] = (
                    f"{tag}: duas estratégias e 3x10 folds"
                )
                run_ids[tag] = run_experiments(
                    config=model_config,
                    records=records,
                    model_tags=[tag],
                    strategies=arguments.strategies,
                    device_name=arguments.device,
                    log_level=arguments.log_level,
                    force_new_run=arguments.force_new_run,
                    reuse_completed_run=arguments.reuse_completed_run,
                    show_epoch_progress=not arguments.no_epoch_progress,
                    progress_event_logger=event_logger,
                )
            print(json.dumps({"execucoes_por_arquitetura": run_ids}, ensure_ascii=False))
        else:
            run_id = run_experiments(
                config=config,
                records=records,
                model_tags=selected_models,
                strategies=arguments.strategies,
                device_name=arguments.device,
                log_level=arguments.log_level,
                force_new_run=arguments.force_new_run,
                reuse_completed_run=arguments.reuse_completed_run,
                show_epoch_progress=not arguments.no_epoch_progress,
                progress_event_logger=event_logger,
            )
            print(f"Execucao concluida: {run_id}")
        return
    if arguments.command == "statistics":
        result = compare_configurations(resolve_path(config, "results"), arguments.run_ids)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    if arguments.command == "train-final":
        path = train_final_model(
            config,
            records,
            arguments.model,
            arguments.strategy,
            {
                "learning_rate": arguments.learning_rate,
                "batch_size": arguments.batch_size,
                "weight_decay": arguments.weight_decay,
            },
            arguments.output,
            arguments.device,
        )
        print(f"Modelo final salvo em {path}")
        return
    if arguments.command == "list-runs":
        rows = CsvResultStore(resolve_path(config, "results")).list_runs()
        print(json.dumps(rows, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
