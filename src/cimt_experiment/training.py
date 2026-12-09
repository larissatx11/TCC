from __future__ import annotations

import gc
import itertools
import json
import math
import os
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import model_config, resolve_path
from .data import PatientRecord
from .dataset import BilateralFundusDataset, build_transform
from .losses import FocalLoss
from .metrics import classification_metrics
from .models import build_model, configure_fine_tuning
from .preprocessing import preprocessing_settings
from .splits import create_repeated_splits, load_splits, validate_splits
from .results import CsvResultStore


def _synchronize_device(device: torch.device) -> None:
    """Espera a GPU terminar para que medições de tempo sejam reais."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _memory_optimization_settings(
    model_settings: dict[str, Any], device: torch.device
) -> dict[str, bool]:
    """Resolve otimizações de memória sem alterar a configuração das outras redes.

    O checkpointing recalcula os blocos do RETFound durante o backward para
    reduzir a memória das ativações. Todo o treinamento permanece em float32,
    como nas demais arquiteturas, e o batch da grade não é modificado.
    """
    is_retfound = model_settings["tag"] == "retfound"
    return {
        "gradient_checkpointing": bool(
            model_settings.get("gradient_checkpointing", is_retfound)
        ),
    }


def _set_gradient_checkpointing(model, enabled: bool) -> None:
    """Liga o recurso nativo do backbone somente durante a fase de treino."""
    setter = getattr(model.backbone, "set_grad_checkpointing", None)
    if enabled and not callable(setter):
        raise RuntimeError(
            "O modelo solicitou gradient checkpointing, mas o backbone não oferece "
            "set_grad_checkpointing()."
        )
    if callable(setter):
        setter(enable=enabled)

def hyperparameter_grid(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Expande as três listas do YAML na grade cartesiana configurada."""
    grid = config["training"]["grid"]
    return [
        {"learning_rate": lr, "batch_size": batch, "weight_decay": decay}
        for lr, batch, decay in itertools.product(
            grid["learning_rate"], grid["batch_size"], grid["weight_decay"]
        )
    ]

def validate_training_setup(
    config: dict[str, Any],
    records: list[PatientRecord],
    model_tags: list[str] | None = None,
    strategies: list[str] | None = None,
    max_splits: int | None = None,
    grid: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Valida entradas do experimento antes de reservar GPU ou criar um run.

    O piloto e o pipeline completo chamam esta mesma função. Isso garante que
    ambos usam a variante de pré-processamento escolhida, o mesmo arquivo de
    splits, hiperparâmetros válidos e imagens completas em disco.
    """
    tags = model_tags or [model["tag"] for model in config["models"]]
    selected_strategies = strategies or config["fine_tuning_strategies"]
    candidates = grid if grid is not None else hyperparameter_grid(config)
    for tag in tags:
        model_config(config, tag)
    invalid_strategies = [
        strategy for strategy in selected_strategies if strategy not in {"full", "partial"}
    ]
    if invalid_strategies:
        raise ValueError(f"Estratégias inválidas: {invalid_strategies}.")
    if config["training"]["max_epochs"] < 1:
        raise ValueError("max_epochs deve ser maior ou igual a 1.")
    if not candidates:
        raise ValueError("A grade de hiperparâmetros não pode estar vazia.")
    for candidate in candidates:
        required = {"learning_rate", "batch_size", "weight_decay"}
        if set(candidate) != required:
            raise ValueError(f"Combinação de hiperparâmetros inválida: {candidate}.")
        if candidate["learning_rate"] <= 0 or candidate["batch_size"] < 1:
            raise ValueError(f"Valores de hiperparâmetros inválidos: {candidate}.")
        if candidate["weight_decay"] < 0:
            raise ValueError(f"weight_decay não pode ser negativo: {candidate}.")

    image_dir = resolve_path(config, "processed_images")
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Pasta de imagens processadas não encontrada: {image_dir}")
    manifest_path = image_dir / "_preprocessing.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifesto do pré-processamento não encontrado: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_settings = preprocessing_settings(config)
    if manifest.get("settings") != expected_settings:
        raise ValueError(
            "Os parâmetros do config não correspondem ao manifesto da pasta "
            f"processada: {image_dir}."
        )

    expected_names = {name for record in records for name in (record.right_eye, record.left_eye)}
    found_names = {path.name for path in image_dir.glob("*.png")}
    missing = sorted(expected_names - found_names)
    unexpected = sorted(found_names - expected_names)
    if missing or unexpected:
        raise ValueError(
            "A pasta processada não corresponde ao dataset: "
            f"{len(missing)} ausente(s), {len(unexpected)} inesperado(s)."
        )

    splits = load_splits(resolve_path(config, "splits"), records)
    validate_splits(splits, {record.patient_id for record in records})
    if max_splits is not None:
        if max_splits < 1:
            raise ValueError("max_splits deve ser maior ou igual a 1.")
        splits = splits[:max_splits]

    return {
        "preprocessing_pipeline": config["preprocessing"].get("selected_pipeline", ""),
        "image_directory": str(image_dir),
        "images": len(found_names),
        "models": len(tags),
        "strategies": len(selected_strategies),
        "folds": len(splits),
        "grid_combinations": len(candidates),
        "candidate_trainings": len(tags)
        * len(selected_strategies)
        * len(splits)
        * len(candidates),
        "test_evaluations": len(tags) * len(selected_strategies) * len(splits),
    }

def _records_for_ids(
    record_map: dict[str, PatientRecord], patient_ids: list[str]
) -> list[PatientRecord]:
    return [record_map[patient_id] for patient_id in patient_ids]

def _loader(
    records: list[PatientRecord],
    image_dir: Path,
    config: dict[str, Any],
    batch_size: int,
    training: bool,
) -> DataLoader:
    """Cria o DataLoader; ``shuffle`` e augmentation existem apenas no treino."""
    dataset = BilateralFundusDataset(records, image_dir, build_transform(config, training))
    workers = config["training"]["num_workers"]
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        # ``spawn`` evita herdar o contexto CUDA do processo do Jupyter e
        # mantém Dataset e transformações isolados nos workers.
        multiprocessing_context="spawn" if workers > 0 else None,
    )

def _step(
    model,
    loader: DataLoader,
    criterion,
    device: torch.device,
    optimizer=None,
    batch_logger: Callable[[int, int], None] | None = None,
) -> tuple[float, list[dict[str, Any]]]:
    """Executa uma epoca de treino ou uma passagem de avaliacao.

    A presenca do otimizador define o modo. Sempre retornamos probabilidades
    por paciente porque elas sao necessarias para AUC e analise posterior.
    """
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    sample_count = 0
    predictions: list[dict[str, Any]] = []
    context = torch.enable_grad() if training else torch.inference_mode()
    total_batches = len(loader)
    # Aproximadamente vinte atualizacoes por fase deixam a barra responsiva
    # sem enviar uma mensagem ao notebook depois de cada lote.
    progress_interval = max(1, total_batches // 20)
    with context:
        for batch_index, batch in enumerate(loader, start=1):
            right = batch["right"].to(device, non_blocking=True)
            left = batch["left"].to(device, non_blocking=True)
            metadata = batch["metadata"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(right, left, metadata)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            probabilities = torch.softmax(logits, dim=1)[:, 1].detach().cpu().tolist()
            total_loss += loss.item() * labels.shape[0]
            sample_count += labels.shape[0]
            predictions.extend(
                {
                    "patient_id": patient_id,
                    "label": int(label),
                    "probability": float(probability),
                }
                for patient_id, label, probability in zip(
                    batch["patient_id"], labels.detach().cpu().tolist(), probabilities
                )
            )
            if batch_logger is not None and (
                batch_index == 1
                or batch_index == total_batches
                or batch_index % progress_interval == 0
            ):
                batch_logger(batch_index, total_batches)
    return total_loss / max(sample_count, 1), predictions

def _fit_candidate(
    model_settings: dict[str, Any],
    strategy: str,
    train_records: list[PatientRecord],
    validation_records: list[PatientRecord],
    image_dir: Path,
    config: dict[str, Any],
    hyperparameters: dict[str, Any],
    device: torch.device,
    random_seed: int,
    epoch_logger: Callable[[int, float, float, float, bool], None] | None = None,
    batch_logger: Callable[[int, str, int, int], None] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Treina uma combinacao da grade e restaura a menor perda de validacao."""
    _synchronize_device(device)
    candidate_started = perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # A primeira reinicializacao torna os pesos novos da MLP reprodutiveis.
    torch.manual_seed(random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)
    model = build_model(model_settings).to(device)
    configure_fine_tuning(model, model_settings["family"], strategy)
    memory_settings = _memory_optimization_settings(model_settings, device)

    # Reiniciar o gerador depois de construir o modelo evita que backbones de
    # tamanhos diferentes consumam quantidades diferentes de numeros aleatorios
    # antes do augmentation. Isso torna comparacoes repetidas mais rastreaveis.
    torch.manual_seed(random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)
    optimizer = AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=hyperparameters["learning_rate"],
        weight_decay=hyperparameters["weight_decay"],
    )
    criterion = FocalLoss(
        config["training"]["focal_alpha"], config["training"]["focal_gamma"]
    ).to(device)
    train_loader = _loader(
        train_records,
        image_dir,
        config,
        hyperparameters["batch_size"],
        training=True,
    )
    validation_loader = _loader(
        validation_records,
        image_dir,
        config,
        hyperparameters["batch_size"],
        training=False,
    )
    _synchronize_device(device)
    setup_seconds = perf_counter() - candidate_started
    training_seconds = 0.0
    validation_seconds = 0.0
    epochs_trained = 0
    best_loss, best_epoch, stale_epochs = math.inf, 0, 0
    best_state: dict[str, torch.Tensor] = {}
    best_predictions: list[dict[str, Any]] = []
    for epoch in range(1, config["training"]["max_epochs"] + 1):
        epochs_trained = epoch
        train_batch_logger = None
        validation_batch_logger = None
        if batch_logger is not None:
            train_batch_logger = lambda current, total: batch_logger(
                epoch, "treino", current, total
            )
            validation_batch_logger = lambda current, total: batch_logger(
                epoch, "validacao", current, total
            )
        _synchronize_device(device)
        phase_started = perf_counter()
        _set_gradient_checkpointing(
            model, memory_settings["gradient_checkpointing"]
        )
        train_loss, _ = _step(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            train_batch_logger,
        )
        _synchronize_device(device)
        training_seconds += perf_counter() - phase_started

        phase_started = perf_counter()
        # A avaliação não precisa recomputar ativações porque não há backward.
        _set_gradient_checkpointing(model, False)
        validation_loss, predictions = _step(
            model,
            validation_loader,
            criterion,
            device,
            batch_logger=validation_batch_logger,
        )
        _synchronize_device(device)
        validation_seconds += perf_counter() - phase_started
        epoch_metrics = classification_metrics(
            [p["label"] for p in predictions], [p["probability"] for p in predictions]
        )
        improved = validation_loss < best_loss
        if epoch_logger is not None:
            epoch_logger(
                epoch,
                train_loss,
                validation_loss,
                epoch_metrics["auc_roc"],
                improved,
            )
        if improved:
            # Early stopping acompanha perda, conforme a metodologia. A AUC e
            # usada depois para escolher a combinacao da grade.
            best_loss, best_epoch, stale_epochs = validation_loss, epoch, 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            best_predictions = predictions
        else:
            stale_epochs += 1
            if stale_epochs >= config["training"]["early_stopping_patience"]:
                break
    metrics = classification_metrics(
        [p["label"] for p in best_predictions], [p["probability"] for p in best_predictions]
    )
    _synchronize_device(device)
    candidate_total_seconds = perf_counter() - candidate_started
    peak_gpu_memory_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2)
        if device.type == "cuda"
        else 0.0
    )
    trial_metrics = {
        "best_epoch": best_epoch,
        "epochs_trained": epochs_trained,
        "validation_loss": best_loss,
        "validation_auc": metrics["auc_roc"],
        # Tempos separados permitem distinguir custo de preparação, treino e
        # validação. O total também inclui métricas e cópia do melhor estado.
        "setup_seconds": setup_seconds,
        "training_seconds": training_seconds,
        "validation_seconds": validation_seconds,
        "candidate_total_seconds": candidate_total_seconds,
        "peak_gpu_memory_mb": peak_gpu_memory_mb,
        # As métricas adicionais são usadas pela comparação de
        # pré-processamentos. As chaves antigas permanecem inalteradas.
        "validation_accuracy": metrics["accuracy"],
        "validation_precision": metrics["precision"],
        "validation_sensitivity": metrics["sensitivity"],
        "validation_specificity": metrics["specificity"],
        "validation_f1_score": metrics["f1_score"],
    }
    # O estado escolhido já está na CPU. Descartar explicitamente modelo,
    # otimizador e DataLoaders impede que dezenas de combinações da grade
    # mantenham contextos CUDA ou workers vivos por mais tempo que o necessário.
    del model, optimizer, criterion, train_loader, validation_loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return best_state, trial_metrics

def run_experiments(
    config: dict[str, Any],
    records: list[PatientRecord],
    model_tags: list[str] | None = None,
    strategies: list[str] | None = None,
    device_name: str | None = None,
    max_splits: int | None = None,
    grid: list[dict[str, Any]] | None = None,
    log_level: str = "fold",
    resume_run_id: str | None = None,
    force_new_run: bool = False,
    reuse_completed_run: bool = False,
    show_epoch_progress: bool = True,
) -> str:
    """Executa modelos x estrategias x folds e persiste cada resultado.

    ``max_splits`` e ``grid`` existem para o notebook piloto. Quando ambos são
    ``None``, o fluxo usa os 30 folds e a grade completa definidos no TCC.
    Por padrão, uma execução interrompida com configuração idêntica é localizada
    automaticamente e os folds já concluídos são pulados. ``resume_run_id``
    permanece disponível para usos avançados. ``force_new_run`` ignora qualquer
    execução anterior. ``reuse_completed_run`` também evita repetir uma execução
    já finalizada, comportamento útil no laço do pipeline completo.

    Níveis de log:
    - ``epoch``: mostra cada época (bom para o piloto);
    - ``trial``: mostra cada combinação da grade;
    - ``fold``: mostra somente início/fim de cada fold (bom para o experimento completo);
    - ``silent``: não imprime progresso.

    ``show_epoch_progress`` exibe no Jupyter uma barra para as épocas e o
    progresso dos lotes da combinação atual. Ela é independente do nível de
    log e pode ser desligada em ambientes que não renderizam widgets.
    """
    if log_level not in {"epoch", "trial", "fold", "silent"}:
        raise ValueError("log_level deve ser: epoch, trial, fold ou silent.")
    torch.manual_seed(config["project"]["seed"])
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        # Evita que o cuDNN escolha algoritmos diferentes entre execuções.
        # Além de melhorar a reprodutibilidade do TCC, esta configuração reduz
        # uma fonte de variação nativa durante o backward das CNNs. O launcher
        # do notebook 03 também usa a API legada estável do cuDNN em um processo
        # novo para cada arquitetura.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    tags = model_tags or [model["tag"] for model in config["models"]]
    selected_strategies = strategies or config["fine_tuning_strategies"]
    candidates = grid if grid is not None else hyperparameter_grid(config)
    # Falha antes de criar a pasta do run caso imagens, manifesto, splits ou
    # parâmetros estejam inconsistentes.
    validate_training_setup(
        config,
        records,
        model_tags=tags,
        strategies=selected_strategies,
        max_splits=max_splits,
        grid=candidates,
    )
    image_dir = resolve_path(config, "processed_images")
    # A carga tambem compara o hash paciente/rotulo, impedindo o uso de um
    # arquivo de splits criado para outra versao do dataset.
    splits = load_splits(resolve_path(config, "splits"), records)
    if max_splits is not None:
        if max_splits < 1:
            raise ValueError("max_splits deve ser maior ou igual a 1.")
        splits = splits[:max_splits]
    record_map = {record.patient_id: record for record in records}
    store = CsvResultStore(resolve_path(config, "results"))

    # Além da configuração científica, guardamos as escolhas feitas apenas no
    # momento da chamada (por exemplo, "usar somente 1 fold" no modo rápido).
    # Sem este bloco, duas execuções com quantidades diferentes de folds ou com
    # grades diferentes teriam snapshots aparentemente iguais.
    stored_config = deepcopy(config)
    stored_config["execution"] = {
        "model_tags": list(tags),
        "strategies": list(selected_strategies),
        "max_splits": max_splits,
        "folds_used": len(splits),
        "grid": deepcopy(candidates),
        "grid_combinations": len(candidates),
        "log_level": log_level,
        "device_count": 1,
        "batch_size_semantics": "single_gpu",
    }
    # Esta chave aparece apenas nos runs do RETFound. Assim, os seis modelos já
    # concluídos em float32 continuam compatíveis e não são treinados novamente,
    # enquanto o run antigo do RETFound (que terminou em OOM) não é misturado ao
    # novo protocolo de memória.
    optimized_models: dict[str, dict[str, Any]] = {}
    for tag in tags:
        settings = model_config(config, tag)
        memory_settings = _memory_optimization_settings(settings, device)
        if any(memory_settings.values()):
            optimized_models[tag] = {
                **memory_settings,
                "compute_precision": "float32",
                "pytorch_cuda_alloc_conf": os.environ.get(
                    "PYTORCH_CUDA_ALLOC_CONF", ""
                ),
            }
    if optimized_models:
        stored_config["execution"]["memory_optimizations"] = optimized_models
    if resume_run_id and force_new_run:
        raise ValueError("Use resume_run_id ou force_new_run, não os dois.")

    skip_completed_run = False
    if resume_run_id:
        store.resume_run(resume_run_id, stored_config)
        run_id = resume_run_id
    else:
        run_id = None
        if not force_new_run:
            run_id = store.find_compatible_run(stored_config, {"running", "failed"})
            if run_id:
                print(
                    f"Execução interrompida encontrada automaticamente: {run_id[:8]}. "
                    "Continuando a partir do primeiro fold não concluído.",
                    flush=True,
                )
                store.resume_run(run_id, stored_config)
            elif reuse_completed_run:
                run_id = store.find_compatible_run(stored_config, {"completed"})
                if run_id:
                    print(
                        f"Execução idêntica já concluída: {run_id[:8]}. Nada será repetido.",
                        flush=True,
                    )
                    skip_completed_run = True
        if run_id is None:
            run_id = store.start_run(stored_config)
    completed_folds = {tuple(item) for item in store.completed_folds(run_id)}
    if skip_completed_run:
        return run_id
    strategies = selected_strategies

    def log(message: str, minimum: str = "fold") -> None:
        levels = {"silent": 0, "fold": 1, "trial": 2, "epoch": 3}
        if levels[log_level] >= levels[minimum]:
            print(message, flush=True)

    total_configurations = len(tags) * len(strategies)
    log(
        f"Execução {run_id[:8]} | dispositivo={device} | "
        "1 GPU | "
        f"{total_configurations} configuração(ões) | {len(splits)} fold(s) | "
        f"{len(candidates)} combinação(ões) da grade"
    )
    for tag, optimization in optimized_models.items():
        log(
            f"Otimizações de memória de {tag}: "
            f"precisão={optimization['compute_precision']} | "
            f"gradient_checkpointing={optimization['gradient_checkpointing']} | "
            f"allocator={optimization['pytorch_cuda_alloc_conf'] or 'padrão'}"
        )
    try:
        # ORDEM ATUAL DE EXECUCAO (o item mais a direita varia primeiro):
        # 1. escolhe um modelo, por exemplo ResNet-50;
        # 2. escolhe uma estrategia, por exemplo full fine-tuning;
        # 3. executa os 30 itens (3 repeticoes x 10 folds) dessa configuracao;
        # 4. somente depois passa para a proxima estrategia/modelo.
        #
        # Assim, uma configuracao fica "presa" nos seus 30 folds ate terminar.
        # Nao executamos todos os modelos no fold 0 antes de passar ao fold 1.
        # Essa ordem operacional nao altera a comparacao estatistica, pois todos
        # os modelos leem o MESMO arquivo de splits e usam os mesmos pares
        # (repeat, fold).
        for tag, strategy, split in itertools.product(tags, strategies, splits):
            settings = model_config(config, tag)
            memory_settings = _memory_optimization_settings(settings, device)
            fold_identity = (tag, strategy, split["repeat"], split["fold"])
            if fold_identity in completed_folds:
                log(
                    f"\n[já concluído] {tag} | {strategy} | "
                    f"repetição {split['repeat'] + 1}, fold {split['fold'] + 1}"
                )
                continue
            log(
                f"\n[{tag} | {strategy}] repetição {split['repeat'] + 1}/3, "
                f"fold {split['fold'] + 1}/10"
            )
            fold_started = perf_counter()

            # Os tres conjuntos abaixo sao recuperados por ID do paciente.
            # Para um mesmo (repeat, fold), eles sao identicos para ResNet,
            # DenseNet, MobileNet, Transformers e todas as demais configuracoes.
            train_records = _records_for_ids(record_map, split["train"])
            validation_records = _records_for_ids(record_map, split["validation"])
            test_records = _records_for_ids(record_map, split["test"])
            # Se a execução parou no meio deste fold, suas tentativas não têm
            # estado de modelo suficiente para continuar. Limpamos somente as
            # tentativas e predições parciais desse fold e o refazemos; folds
            # com métrica final permanecem intactos.
            store.clear_trials_for_fold(
                run_id,
                {
                    "model_tag": tag,
                    "strategy": strategy,
                    "repeat": split["repeat"],
                    "fold": split["fold"],
                },
            )
            best_selection = -math.inf
            selected: tuple[dict[str, torch.Tensor], dict[str, Any]] | None = None
            search_started = perf_counter()
            for grid_index, hyperparameters in enumerate(candidates):
                # Em CADA fold, todas as combinações configuradas são treinadas
                # usando o mesmo treino e comparadas na mesma validacao interna.
                # Apenas a melhor AUC de validacao segue para o teste daquele fold.
                # A semente depende apenas do fold e da posicao na grade. Assim,
                # arquiteturas diferentes usam a mesma semente experimental.
                trial_seed = (
                    config["project"]["seed"]
                    + split["repeat"] * 10_000
                    + split["fold"] * 100
                    + grid_index
                )

                log(
                    f"  grade {grid_index + 1}/{len(candidates)}: "
                    f"lr={hyperparameters['learning_rate']}, "
                    f"batch={hyperparameters['batch_size']}, "
                    f"wd={hyperparameters['weight_decay']}",
                    "trial",
                )

                # Uma única barra acompanha a combinação atual dentro do fold.
                # ``leave=False`` no experimento completo evita acumular 18
                # barras por fold; durante o treino ela continua visível.
                epoch_progress = None
                epochs_executed = 0
                if show_epoch_progress and log_level != "silent":
                    epoch_progress = tqdm(
                        total=config["training"]["max_epochs"],
                        desc=(
                            f"{tag}:{strategy} | rep {split['repeat'] + 1} "
                            f"fold {split['fold'] + 1} | grade {grid_index + 1}/{len(candidates)}"
                        ),
                        unit="época",
                        leave=log_level in {"epoch", "trial"},
                        dynamic_ncols=True,
                    )

                def show_epoch(
                    epoch: int,
                    train_loss: float,
                    validation_loss: float,
                    validation_auc: float,
                    improved: bool,
                ) -> None:
                    nonlocal epochs_executed
                    epochs_executed = epoch
                    if epoch_progress is not None:
                        epoch_progress.update(max(0.0, epoch - epoch_progress.n))
                        epoch_progress.set_postfix(
                            treino=f"{train_loss:.4f}",
                            val=f"{validation_loss:.4f}",
                            auc=f"{validation_auc:.4f}",
                            melhor="sim" if improved else "não",
                            refresh=True,
                        )
                    else:
                        # No pipeline completo a barra foi removida. Uma linha
                        # por época é suficiente para confirmar que o treino
                        # continua avançando sem acumular atualizações de tqdm
                        # na saída do Jupyter.
                        log(
                            f"    época {epoch:02d} | treino={train_loss:.4f} | "
                            f"val={validation_loss:.4f} | AUC={validation_auc:.4f} | "
                            f"melhor={'sim' if improved else 'não'}",
                            "epoch",
                        )

                def show_batch(
                    epoch: int,
                    phase: str,
                    batch_index: int,
                    batch_total: int,
                ) -> None:
                    """Atualiza a barra dentro da época sem criar outro processo."""
                    if epoch_progress is not None:
                        fraction = batch_index / batch_total
                        phase_fraction = (
                            0.5 * fraction
                            if phase == "treino"
                            else 0.5 + 0.5 * fraction
                        )
                        target = (epoch - 1) + phase_fraction
                        epoch_progress.update(max(0.0, target - epoch_progress.n))
                        epoch_progress.set_postfix(
                            fase=phase,
                            lote=f"{batch_index}/{batch_total}",
                            refresh=True,
                        )

                try:
                    state, trial = _fit_candidate(
                        settings,
                        strategy,
                        train_records,
                        validation_records,
                        image_dir,
                        config,
                        hyperparameters,
                        device,
                        trial_seed,
                        show_epoch
                        if epoch_progress is not None or log_level == "epoch"
                        else None,
                        show_batch if epoch_progress is not None else None,
                    )
                finally:
                    if epoch_progress is not None:
                        # Early stopping pode encerrar antes de max_epochs. Nesse
                        # caso ajustamos o total ao que realmente foi executado,
                        # para a barra terminar em 100% em vez de parecer travada.
                        if 0 < epochs_executed < epoch_progress.total:
                            epoch_progress.total = epochs_executed
                        epoch_progress.refresh()
                        epoch_progress.close()
                log(
                    f"    melhor época={trial['best_epoch']} | "
                    f"AUC val={trial['validation_auc']:.4f}",
                    "trial",
                )
                store.save_trial(
                    run_id,
                    {
                        "model_tag": tag,
                        "strategy": strategy,
                        "repeat": split["repeat"],
                        "fold": split["fold"],
                        "hyperparameters": hyperparameters,
                        **trial,
                    },
                )
                if trial["validation_auc"] > best_selection:
                    # O conjunto de teste continua intocado durante esta escolha.
                    best_selection = trial["validation_auc"]
                    selected = (state, {**trial, "hyperparameters": deepcopy(hyperparameters)})
            hyperparameter_search_seconds = perf_counter() - search_started
            assert selected is not None
            state, selection = selected

            # O teste externo e acessado uma unica vez por configuracao/fold,
            # depois que a melhor combinacao da grade ja foi escolhida sem olhar
            # os rotulos ou metricas desse teste.
            test_setup_started = perf_counter()
            model = build_model(settings, pretrained=False).to(device)
            configure_fine_tuning(model, settings["family"], strategy)
            model.load_state_dict(state)
            total_parameters = sum(parameter.numel() for parameter in model.parameters())
            trainable_parameters = sum(
                parameter.numel() for parameter in model.parameters() if parameter.requires_grad
            )
            criterion = FocalLoss(
                config["training"]["focal_alpha"], config["training"]["focal_gamma"]
            ).to(device)
            test_loader = _loader(
                test_records,
                image_dir,
                config,
                selection["hyperparameters"]["batch_size"],
                training=False,
            )
            _synchronize_device(device)
            test_setup_seconds = perf_counter() - test_setup_started
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            _synchronize_device(device)
            test_started = perf_counter()
            test_loss, predictions = _step(model, test_loader, criterion, device)
            _synchronize_device(device)
            test_evaluation_seconds = perf_counter() - test_started
            test_peak_gpu_memory_mb = (
                torch.cuda.max_memory_allocated(device) / (1024**2)
                if device.type == "cuda"
                else 0.0
            )
            metrics = classification_metrics(
                [p["label"] for p in predictions], [p["probability"] for p in predictions]
            )
            metrics["loss"] = test_loss
            metrics.update(
                {
                    # Contexto necessário para interpretar e reproduzir os
                    # tempos sem precisar reconstruí-lo a partir de outros CSVs.
                    "device": str(device),
                    "device_name": (
                        torch.cuda.get_device_name(device)
                        if device.type == "cuda"
                        else "CPU"
                    ),
                    "torch_version": torch.__version__,
                    "cuda_runtime_version": torch.version.cuda or "",
                    "cudnn_version": torch.backends.cudnn.version() or "",
                    "cudnn_deterministic": torch.backends.cudnn.deterministic,
                    "cudnn_benchmark": torch.backends.cudnn.benchmark,
                    "cudnn_v8_api_disabled": os.environ.get(
                        "TORCH_CUDNN_V8_API_DISABLED", "0"
                    ),
                    # Nome separado de ``precision``, que continua sendo a
                    # métrica estatística de valor preditivo positivo.
                    "compute_precision": "float32",
                    "gradient_checkpointing": memory_settings[
                        "gradient_checkpointing"
                    ],
                    "pytorch_cuda_alloc_conf": os.environ.get(
                        "PYTORCH_CUDA_ALLOC_CONF", ""
                    ),
                    "image_size": config["data"]["image_size"],
                    "num_workers": config["training"]["num_workers"],
                    "train_patients": len(train_records),
                    "validation_patients": len(validation_records),
                    "test_patients": len(test_records),
                    "selected_learning_rate": selection["hyperparameters"]["learning_rate"],
                    "selected_batch_size": selection["hyperparameters"]["batch_size"],
                    "selected_weight_decay": selection["hyperparameters"]["weight_decay"],
                    "selected_best_epoch": selection["best_epoch"],
                    "selected_epochs_trained": selection["epochs_trained"],
                    "selected_validation_auc": selection["validation_auc"],
                    "selected_setup_seconds": selection["setup_seconds"],
                    "selected_training_seconds": selection["training_seconds"],
                    "selected_validation_seconds": selection["validation_seconds"],
                    "selected_candidate_total_seconds": selection[
                        "candidate_total_seconds"
                    ],
                    "hyperparameter_search_seconds": hyperparameter_search_seconds,
                    "test_setup_seconds": test_setup_seconds,
                    # Inclui DataLoader + forward de todo o conjunto de teste.
                    # A latência pura da aplicação continua sendo medida pelo
                    # benchmark separado do notebook de resultados.
                    "test_evaluation_seconds": test_evaluation_seconds,
                    "test_evaluation_patients_per_second": (
                        len(test_records) / test_evaluation_seconds
                        if test_evaluation_seconds > 0
                        else 0.0
                    ),
                    "fold_total_seconds": perf_counter() - fold_started,
                    "total_parameters": total_parameters,
                    "trainable_parameters": trainable_parameters,
                    "selected_peak_gpu_memory_mb": selection["peak_gpu_memory_mb"],
                    "test_peak_gpu_memory_mb": test_peak_gpu_memory_mb,
                }
            )
            log(
                f"  teste: AUC={metrics['auc_roc']:.4f} | "
                f"sens={metrics['sensitivity']:.4f} | esp={metrics['specificity']:.4f} | "
                f"F1={metrics['f1_score']:.4f}"
            )
            checkpoint_reference = ""
            if config.get("storage", {}).get("save_fold_checkpoints", False):
                # Opcional: útil para depuração, mas pode ocupar centenas de GB
                # no pipeline completo. Não é necessário para o Wilcoxon.
                checkpoint_dir = resolve_path(config, "checkpoints") / run_id
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                checkpoint = checkpoint_dir / f"{tag}_{strategy}_r{split['repeat']}_f{split['fold']}.pt"
                torch.save(
                    {
                        "model_state": state,
                        "model_settings": settings,
                        "strategy": strategy,
                        "hyperparameters": selection["hyperparameters"],
                        "age_min": config["data"]["age_min"],
                        "age_max": config["data"]["age_max"],
                        "image_size": config["data"]["image_size"],
                    },
                    checkpoint,
                )
                checkpoint_reference = checkpoint.relative_to(Path(config["_root"])).as_posix()
            identity = {
                "model_tag": tag,
                "strategy": strategy,
                "repeat": split["repeat"],
                "fold": split["fold"],
            }
            stored_predictions = (
                predictions
                if config.get("storage", {}).get("save_test_predictions", True)
                else []
            )
            store.save_fold(
                run_id, identity, metrics, checkpoint_reference, stored_predictions
            )
            del model, state, selection
            # Em execuções longas, especialmente quando iniciadas pelo
            # Jupyter, a coleta explícita garante que DataLoaders, workers e
            # referências cíclicas do fold anterior sejam descartados antes
            # de começar o próximo fold.
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        store.finish_run(run_id)
        log(f"\nExecução concluída. run_id={run_id}")
    except (Exception, KeyboardInterrupt):
        store.finish_run(run_id, "failed")
        log(f"\nExecução interrompida. Resultados parciais mantidos no run_id={run_id}")
        raise
    return run_id

def train_final_model(
    config: dict[str, Any],
    records: list[PatientRecord],
    tag: str,
    strategy: str,
    hyperparameters: dict[str, Any],
    output_path: str | Path,
    device_name: str | None = None,
    provenance: dict[str, Any] | None = None,
) -> Path:
    """Estima a melhor epoca em holdout e retreina a configuracao em toda a coorte."""
    torch.manual_seed(config["project"]["seed"])
    # Mesmas opções usadas em run_experiments; não muda o protocolo do modelo.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    output_path = Path(output_path)
    if not output_path.is_absolute():
        output_path = Path(config["_root"]) / output_path
    if output_path.exists():
        raise FileExistsError(f"Checkpoint já existe: {output_path}. Use outro destino.")
    _synchronize_device(device)
    final_started = perf_counter()
    settings = model_config(config, tag)
    holdout = create_repeated_splits(
        records,
        n_splits=5,
        n_repeats=1,
        validation_fraction=0.2,
        seeds=[config["project"]["seed"]],
    )[0]
    record_map = {record.patient_id: record for record in records}
    development_ids = holdout["train"] + holdout["validation"]
    development_records = _records_for_ids(record_map, development_ids)
    validation_records = _records_for_ids(record_map, holdout["test"])
    print(f"[{tag} | {strategy}] Selecionando o número de épocas em holdout...", flush=True)
    holdout_state, selection = _fit_candidate(
        settings,
        strategy,
        development_records,
        validation_records,
        resolve_path(config, "processed_images"),
        config,
        hyperparameters,
        device,
        config["project"]["seed"],
        epoch_logger=lambda epoch, train, val, auc, improved: print(
            f"  holdout época {epoch:02d} | treino={train:.4f} | val={val:.4f} | AUC={auc:.4f}", flush=True
        ),
    )
    del holdout_state
    gc.collect()
    holdout_seconds = perf_counter() - final_started
    torch.manual_seed(config["project"]["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["project"]["seed"])
    model = build_model(settings).to(device)
    configure_fine_tuning(model, settings["family"], strategy)
    memory_settings = _memory_optimization_settings(settings, device)
    _set_gradient_checkpointing(
        model, memory_settings["gradient_checkpointing"]
    )
    optimizer = AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=hyperparameters["learning_rate"],
        weight_decay=hyperparameters["weight_decay"],
    )
    criterion = FocalLoss(
        config["training"]["focal_alpha"], config["training"]["focal_gamma"]
    ).to(device)
    loader = _loader(
        records,
        resolve_path(config, "processed_images"),
        config,
        hyperparameters["batch_size"],
        training=True,
    )
    # O holdout define apenas a quantidade de épocas. O modelo é reinicializado
    # e retreinado em toda a coorte; não é usado para reestimar AUC de teste.
    _synchronize_device(device)
    refit_started = perf_counter()
    print(f"[{tag} | {strategy}] Retreino em {len(records)} pacientes, {selection['best_epoch']} épocas.", flush=True)
    for epoch in range(1, selection["best_epoch"] + 1):
        loss, _ = _step(
            model,
            loader,
            criterion,
            device,
            optimizer,
        )
        print(f"  final época {epoch:02d}/{selection['best_epoch']} | treino={loss:.4f}", flush=True)
    _synchronize_device(device)
    refit_seconds = perf_counter() - refit_started
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "weights_trained": True,
        "training_scope": "full_cohort_refit_not_cross_validation_test_model",
        "preprocessing_settings": preprocessing_settings(config),
        "config": {k: deepcopy(v) for k, v in config.items() if not k.startswith("_")},
        "selection_provenance": provenance or {},
        "training_patients": len(records),
        "seed": config["project"]["seed"],
        "holdout_seconds": holdout_seconds,
        "refit_training_seconds": refit_seconds,
        "total_seconds_before_save": perf_counter() - final_started,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_v8_api_disabled": os.environ.get("TORCH_CUDNN_V8_API_DISABLED", "0"),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "parameters_total": sum(p.numel() for p in model.parameters()),
        "parameters_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    payload = {
            **metadata,
            "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "model_settings": settings,
            "strategy": strategy,
            "hyperparameters": hyperparameters,
            "selected_epochs": selection["best_epoch"],
            "holdout_validation_auc": selection["validation_auc"],
            "age_min": config["data"]["age_min"],
            "age_max": config["data"]["age_max"],
            "image_size": config["data"]["image_size"],
            "compute_precision": "float32",
            "gradient_checkpointing": memory_settings["gradient_checkpointing"],
    }
    temporary = output_path.with_suffix(".pt.tmp")
    torch.save(
        payload, temporary,
    )
    temporary.replace(output_path)
    from .final_models import write_json
    write_json(output_path.with_suffix(".json"), {k: v for k, v in payload.items() if k != "model_state"})
    print(f"Checkpoint salvo em {output_path}", flush=True)
    return output_path.resolve()
