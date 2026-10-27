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
from .training import (
    hyperparameter_grid,
    initialize_distributed,
    run_experiments,
    shutdown_distributed,
    train_final_model,
)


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
        help="Desativa a barra tqdm de épocas e lotes.",
    )
    train.add_argument(
        "--max-splits",
        type=int,
        help="Limita os folds somente para um piloto; omita no experimento final.",
    )
    train.add_argument(
        "--max-epochs",
        type=int,
        help="Sobrescreve as épocas máximas somente para um piloto.",
    )
    train.add_argument(
        "--grid-limit",
        type=int,
        help="Usa as primeiras N combinações da grade somente para um piloto.",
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
        if arguments.max_epochs is not None:
            if arguments.max_epochs < 1:
                raise ValueError("--max-epochs deve ser maior ou igual a 1.")
            config["training"]["max_epochs"] = arguments.max_epochs
        grid = hyperparameter_grid(config)
        if arguments.grid_limit is not None:
            if arguments.grid_limit < 1:
                raise ValueError("--grid-limit deve ser maior ou igual a 1.")
            grid = grid[: arguments.grid_limit]
        selected_models = arguments.models or [item["tag"] for item in config["models"]]
        distributed = initialize_distributed(config)
        try:
            if distributed.enabled and arguments.device:
                raise ValueError(
                    "Não use --device com torchrun; LOCAL_RANK seleciona uma GPU por processo."
                )
            if arguments.separate_model_runs:
                run_ids: dict[str, str] = {}
                for tag in selected_models:
                    model_config = deepcopy(config)
                    model_config["experiment"]["name"] = f"pipeline_tcc_{tag}"
                    escopo = (
                        "3x10 folds e grade completa"
                        if arguments.max_splits is None and arguments.grid_limit is None
                        else (
                            f"piloto com {arguments.max_splits or 'todos os'} fold(s), "
                            f"{len(grid)} combinação(ões) e "
                            f"{config['training']['max_epochs']} época(s) máximas"
                        )
                    )
                    model_config["experiment"]["description"] = (
                        f"{tag}: {len(arguments.strategies or config['fine_tuning_strategies'])} "
                        f"estratégia(s), {escopo}"
                    )
                    run_ids[tag] = run_experiments(
                        config=model_config,
                        records=records,
                        model_tags=[tag],
                        strategies=arguments.strategies,
                        device_name=arguments.device,
                        max_splits=arguments.max_splits,
                        grid=grid,
                        log_level=arguments.log_level,
                        force_new_run=arguments.force_new_run,
                        reuse_completed_run=arguments.reuse_completed_run,
                        show_epoch_progress=not arguments.no_epoch_progress,
                        distributed_context=distributed,
                    )
                if distributed.is_main:
                    print(
                        json.dumps(
                            {"execucoes_por_arquitetura": run_ids}, ensure_ascii=False
                        )
                    )
            else:
                run_id = run_experiments(
                    config=config,
                    records=records,
                    model_tags=selected_models,
                    strategies=arguments.strategies,
                    device_name=arguments.device,
                    max_splits=arguments.max_splits,
                    grid=grid,
                    log_level=arguments.log_level,
                    force_new_run=arguments.force_new_run,
                    reuse_completed_run=arguments.reuse_completed_run,
                    show_epoch_progress=not arguments.no_epoch_progress,
                    distributed_context=distributed,
                )
                if distributed.is_main:
                    print(f"Execucao concluida: {run_id}")
        finally:
            shutdown_distributed(distributed)
        return
    if arguments.command == "statistics":
        # SciPy é pesado e contém extensões nativas. Importá-lo somente neste
        # comando impede que cada worker do DataLoader o carregue ao recriar a
        # CLI com multiprocessing="spawn" durante o treinamento.
        from .statistics import compare_configurations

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
