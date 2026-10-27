from __future__ import annotations

import itertools
import json
import math
import os
from copy import deepcopy
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW
from torch.utils.data import DataLoader, Sampler
from torch.utils.data.distributed import DistributedSampler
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


@dataclass(frozen=True)
class DistributedContext:
    """Informações do processo DDP atual; ``enabled=False`` preserva uma GPU."""

    enabled: bool = False
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    backend: str = "none"

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @property
    def device(self) -> torch.device:
        return torch.device(f"cuda:{self.local_rank}" if self.enabled else "cpu")


class DistributedEvalSampler(Sampler[int]):
    """Divide validação/teste sem completar o último shard com duplicatas."""

    def __init__(self, dataset, rank: int, world_size: int) -> None:
        self.dataset = dataset
        self.rank = rank
        self.world_size = world_size

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.world_size))

    def __len__(self) -> int:
        remaining = max(0, len(self.dataset) - self.rank)
        return (remaining + self.world_size - 1) // self.world_size


def initialize_distributed(config: dict[str, Any]) -> DistributedContext:
    """Inicializa NCCL quando o processo foi lançado pelo ``torchrun``."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return DistributedContext()
    distributed_config = config.get("distributed", {})
    if not distributed_config.get("enabled", False):
        raise RuntimeError(
            "torchrun iniciou mais de um processo, mas distributed.enabled está false."
        )
    if not torch.cuda.is_available():
        raise RuntimeError("DDP com NCCL exige GPUs CUDA disponíveis.")
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    configured_world_size = int(distributed_config.get("nproc_per_node", world_size))
    if world_size != configured_world_size:
        raise RuntimeError(
            f"torchrun iniciou {world_size} ranks, mas config.yaml define "
            f"nproc_per_node={configured_world_size}."
        )
    if world_size > torch.cuda.device_count():
        raise RuntimeError(
            f"torchrun iniciou {world_size} processos, mas só há "
            f"{torch.cuda.device_count()} GPUs visíveis."
        )
    torch.cuda.set_device(local_rank)
    backend = distributed_config.get("backend", "nccl")
    if backend != "nccl":
        raise ValueError("Este projeto suporta DDP em GPU somente com backend NCCL.")
    timeout_seconds = int(distributed_config.get("timeout_seconds", 600))
    dist.init_process_group(
        backend=backend,
        init_method="env://",
        timeout=timedelta(seconds=timeout_seconds),
        device_id=torch.device(f"cuda:{local_rank}"),
    )
    return DistributedContext(True, rank, local_rank, world_size, backend)


def shutdown_distributed(context: DistributedContext) -> None:
    """Libera o grupo mesmo após exceções Python; torchrun cuida de falhas fatais."""
    if context.enabled and dist.is_initialized():
        try:
            dist.destroy_process_group()
        except Exception:
            # Não mascara a exceção original durante uma falha do NCCL/driver.
            pass


def _barrier(context: DistributedContext) -> None:
    if context.enabled:
        dist.barrier(device_ids=[context.local_rank])


def _broadcast_object(value: Any, context: DistributedContext) -> Any:
    if not context.enabled:
        return value
    container = [value if context.is_main else None]
    dist.broadcast_object_list(container, src=0, device=context.device)
    return container[0]


def _distributed_max(value: float, context: DistributedContext) -> float:
    if not context.enabled:
        return value
    tensor = torch.tensor(value, dtype=torch.float64, device=context.device)
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return float(tensor.item())


def _distributed_loss(
    local_loss: float,
    local_count: int,
    context: DistributedContext,
) -> float:
    if not context.enabled:
        return local_loss
    totals = torch.tensor(
        [local_loss * local_count, float(local_count)],
        dtype=torch.float64,
        device=context.device,
    )
    dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    return float((totals[0] / totals[1].clamp_min(1)).item())


def _gather_predictions(
    local_predictions: list[dict[str, Any]],
    context: DistributedContext,
) -> list[dict[str, Any]]:
    if not context.enabled:
        return local_predictions
    # Os shards têm poucas centenas de registros e contêm patient_id em texto;
    # all_gather_object mantém o código legível sem trafegar tensores grandes.
    gathered: list[list[dict[str, Any]] | None] = [None] * context.world_size
    dist.all_gather_object(gathered, local_predictions)
    return [row for shard in gathered if shard is not None for row in shard]


def _unwrap_model(model):
    return model.module if isinstance(model, DistributedDataParallel) else model


def _synchronize_model_buffers(model, context: DistributedContext) -> None:
    """Iguala buffers não treináveis antes de validação/teste no DDP.

    Com BatchNorm normal, cada rank atualiza localmente ``running_mean``,
    ``running_var`` e ``num_batches_tracked`` durante o treino. O DDP transmite
    esses buffers no início do próximo *forward*, mas a validação usa o módulo
    desembrulhado para dividir o conjunto sem duplicar pacientes. Por isso,
    transmitimos explicitamente o estado do rank 0 ao terminar cada época.

    Essa sincronização não transforma BatchNorm em SyncBatchNorm: as
    estatísticas de cada lote continuam locais durante o treino. Ela apenas
    garante que validação, early stopping e o estado salvo sejam idênticos em
    todos os ranks, sem executar o coletivo nativo que causou o SIGSEGV.
    """
    if not context.enabled:
        return
    for buffer in _unwrap_model(model).buffers():
        dist.broadcast(buffer, src=0)


def _synchronize_device(device: torch.device) -> None:
    """Espera a GPU terminar para que medições de tempo sejam reais."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)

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
    distributed_context: DistributedContext | None = None,
    sampler_seed: int = 0,
) -> DataLoader:
    """Cria o DataLoader; ``shuffle`` e augmentation existem apenas no treino."""
    context = distributed_context or DistributedContext()
    dataset = BilateralFundusDataset(records, image_dir, build_transform(config, training))
    configured_workers = config["training"]["num_workers"]
    workers = (
        max(1, configured_workers // context.world_size)
        if context.enabled and configured_workers > 0
        else configured_workers
    )
    sampler = None
    per_device_batch = batch_size
    if context.enabled:
        if batch_size % context.world_size != 0:
            raise ValueError(
                f"O batch global {batch_size} deve ser divisível por "
                f"world_size={context.world_size}."
            )
        per_device_batch = batch_size // context.world_size
        if training:
            sampler = DistributedSampler(
                dataset,
                num_replicas=context.world_size,
                rank=context.rank,
                shuffle=True,
                seed=sampler_seed,
                drop_last=False,
            )
        else:
            sampler = DistributedEvalSampler(dataset, context.rank, context.world_size)
    return DataLoader(
        dataset,
        batch_size=per_device_batch,
        shuffle=training and sampler is None,
        sampler=sampler,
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
    distributed_context: DistributedContext | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Treina uma combinacao da grade e restaura a menor perda de validacao."""
    context = distributed_context or DistributedContext()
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
    if context.enabled:
        if config.get("distributed", {}).get("sync_batchnorm", True):
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DistributedDataParallel(
            model,
            device_ids=[context.local_rank],
            output_device=context.local_rank,
            # BatchNorm atualiza seus buffers localmente em cada rank durante
            # o treino. Não precisamos transmiti-los antes de todo forward:
            # `_synchronize_model_buffers` já copia o estado do rank 0 antes
            # da validação/teste. Desativar esta transmissão também evita a
            # interação instável entre DDP, BatchNorm e o backbone reutilizado
            # para OD/OE observada neste ambiente.
            broadcast_buffers=config.get("distributed", {}).get(
                "broadcast_buffers", False
            ),
            find_unused_parameters=False,
            # Reutiliza os buckets como views dos gradientes depois da primeira
            # iteração, reduzindo a memória de pico sem alterar o treinamento.
            gradient_as_bucket_view=True,
        )

    # Reiniciar o gerador depois de construir o modelo evita que backbones de
    # tamanhos diferentes consumam quantidades diferentes de numeros aleatorios
    # antes do augmentation. Isso torna comparacoes repetidas mais rastreaveis.
    torch.manual_seed(random_seed + context.rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed + context.rank)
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
        distributed_context=context,
        sampler_seed=random_seed,
    )
    validation_loader = _loader(
        validation_records,
        image_dir,
        config,
        hyperparameters["batch_size"],
        training=False,
        distributed_context=context,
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
        if isinstance(train_loader.sampler, DistributedSampler):
            train_loader.sampler.set_epoch(epoch)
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
        train_loss, _ = _step(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            train_batch_logger,
        )
        train_loss = _distributed_loss(
            train_loss, len(train_loader.sampler), context
        )
        _synchronize_device(device)
        training_seconds += perf_counter() - phase_started

        # SyncBatchNorm apresentou uma falha nativa (SIGSEGV) no ambiente do
        # experimento. Com BatchNorm normal, os buffers de cada réplica podem
        # terminar a época diferentes; igualá-los aqui torna a validação e o
        # checkpoint determinísticos entre os ranks.
        _synchronize_model_buffers(model, context)
        phase_started = perf_counter()
        validation_loss, predictions = _step(
            _unwrap_model(model),
            validation_loader,
            criterion,
            device,
            batch_logger=validation_batch_logger,
        )
        validation_loss = _distributed_loss(
            validation_loss, len(validation_loader.sampler), context
        )
        predictions = _gather_predictions(predictions, context)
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
                for key, value in _unwrap_model(model).state_dict().items()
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
    setup_seconds = _distributed_max(setup_seconds, context)
    training_seconds = _distributed_max(training_seconds, context)
    validation_seconds = _distributed_max(validation_seconds, context)
    candidate_total_seconds = _distributed_max(candidate_total_seconds, context)
    peak_gpu_memory_mb = _distributed_max(peak_gpu_memory_mb, context)
    return best_state, {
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
    distributed_context: DistributedContext | None = None,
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
    context = distributed_context or DistributedContext()
    torch.manual_seed(config["project"]["seed"])
    device = (
        torch.device(f"cuda:{context.local_rank}")
        if context.enabled
        else torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    )
    tags = model_tags or [model["tag"] for model in config["models"]]
    selected_strategies = strategies or config["fine_tuning_strategies"]
    candidates = grid if grid is not None else hyperparameter_grid(config)
    if context.enabled:
        invalid_batches = [
            item["batch_size"]
            for item in candidates
            if item["batch_size"] % context.world_size != 0
        ]
        if invalid_batches:
            raise ValueError(
                "No DDP, cada batch global deve ser divisível pelo número de GPUs. "
                f"Valores inválidos: {invalid_batches}; world_size={context.world_size}."
            )
        configured_workers = int(config["training"]["num_workers"])
        if configured_workers and configured_workers % context.world_size != 0:
            raise ValueError(
                "training.num_workers deve ser zero ou divisível pelo número de GPUs "
                f"({context.world_size})."
            )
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
    store = CsvResultStore(resolve_path(config, "results")) if context.is_main else None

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
        "distributed": {
            "enabled": context.enabled,
            "backend": context.backend,
            "world_size": context.world_size,
            "batch_size_semantics": "global",
        },
    }
    if resume_run_id and force_new_run:
        raise ValueError("Use resume_run_id ou force_new_run, não os dois.")

    run_setup = None
    if context.is_main:
        assert store is not None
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
        completed = sorted(store.completed_folds(run_id))
        run_setup = {
            "run_id": run_id,
            "completed_folds": completed,
            "skip_completed_run": skip_completed_run,
        }
    run_setup = _broadcast_object(run_setup, context)
    run_id = run_setup["run_id"]
    completed_folds = {tuple(item) for item in run_setup["completed_folds"]}
    if run_setup["skip_completed_run"]:
        return run_id
    strategies = selected_strategies

    def log(message: str, minimum: str = "fold") -> None:
        levels = {"silent": 0, "fold": 1, "trial": 2, "epoch": 3}
        if context.is_main and levels[log_level] >= levels[minimum]:
            print(message, flush=True)

    total_configurations = len(tags) * len(strategies)
    log(
        f"Execução {run_id[:8]} | dispositivo={device} | "
        f"DDP={context.enabled} ({context.world_size} GPU(s)) | "
        f"{total_configurations} configuração(ões) | {len(splits)} fold(s) | "
        f"{len(candidates)} combinação(ões) da grade"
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
            if context.is_main:
                assert store is not None
                store.clear_trials_for_fold(
                    run_id,
                    {
                        "model_tag": tag,
                        "strategy": strategy,
                        "repeat": split["repeat"],
                        "fold": split["fold"],
                    },
                )
            _barrier(context)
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
                if context.is_main and show_epoch_progress and log_level != "silent":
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
                        show_epoch if epoch_progress is not None else None,
                        show_batch if epoch_progress is not None else None,
                        context,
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
                if context.is_main:
                    assert store is not None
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
            hyperparameter_search_seconds = _distributed_max(
                perf_counter() - search_started, context
            )
            assert selected is not None
            state, selection = selected

            # O teste externo e acessado uma unica vez por configuracao/fold,
            # depois que a melhor combinacao da grade ja foi escolhida sem olhar
            # os rotulos ou metricas desse teste.
            test_setup_started = perf_counter()
            model = build_model(settings, pretrained=False).to(device)
            configure_fine_tuning(model, settings["family"], strategy)
            model.load_state_dict(state)
            # Em condições normais todos os ranks carregam o mesmo estado.
            # A transmissão explícita também protege o teste caso uma versão
            # futura altere a forma como o melhor estado é selecionado.
            _synchronize_model_buffers(model, context)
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
                distributed_context=context,
            )
            _synchronize_device(device)
            test_setup_seconds = perf_counter() - test_setup_started
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            _synchronize_device(device)
            test_started = perf_counter()
            test_loss, predictions = _step(model, test_loader, criterion, device)
            test_loss = _distributed_loss(
                test_loss, len(test_loader.sampler), context
            )
            predictions = _gather_predictions(predictions, context)
            _synchronize_device(device)
            test_evaluation_seconds = _distributed_max(
                perf_counter() - test_started, context
            )
            test_peak_gpu_memory_mb = (
                torch.cuda.max_memory_allocated(device) / (1024**2)
                if device.type == "cuda"
                else 0.0
            )
            test_peak_gpu_memory_mb = _distributed_max(
                test_peak_gpu_memory_mb, context
            )
            test_setup_seconds = _distributed_max(test_setup_seconds, context)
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
                        " | ".join(
                            torch.cuda.get_device_name(index)
                            for index in range(context.world_size)
                        )
                        if context.enabled
                        else (
                            torch.cuda.get_device_name(device)
                            if device.type == "cuda"
                            else "CPU"
                        )
                    ),
                    "distributed": context.enabled,
                    "distributed_backend": context.backend,
                    "world_size": context.world_size,
                    "global_batch_size": selection["hyperparameters"]["batch_size"],
                    "batch_size_per_device": (
                        selection["hyperparameters"]["batch_size"] // context.world_size
                    ),
                    "workers_per_rank": (
                        max(1, config["training"]["num_workers"] // context.world_size)
                        if context.enabled and config["training"]["num_workers"] > 0
                        else config["training"]["num_workers"]
                    ),
                    "sync_batchnorm": bool(
                        context.enabled
                        and config.get("distributed", {}).get("sync_batchnorm", True)
                    ),
                    "ddp_broadcast_buffers": bool(
                        context.enabled
                        and config.get("distributed", {}).get(
                            "broadcast_buffers", False
                        )
                    ),
                    "torch_version": torch.__version__,
                    "cuda_runtime_version": torch.version.cuda or "",
                    "cudnn_version": torch.backends.cudnn.version() or "",
                    "nccl_version": (
                        ".".join(map(str, torch.cuda.nccl.version()))
                        if context.enabled
                        else ""
                    ),
                    "monitoring_file": os.environ.get("CIMT_MONITORING_FILE", ""),
                    "ddp_log_directory": os.environ.get("CIMT_DDP_LOG_DIRECTORY", ""),
                    # Nome separado de ``precision``, que continua sendo a
                    # métrica estatística de valor preditivo positivo.
                    "compute_precision": "float32",
                    "image_size": config["data"]["image_size"],
                    "num_workers": config["training"]["num_workers"],
                    "train_patients": len(train_records),
                    "training_sampler_padding": (
                        math.ceil(len(train_records) / context.world_size)
                        * context.world_size
                        - len(train_records)
                        if context.enabled
                        else 0
                    ),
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
            if context.is_main and config.get("storage", {}).get(
                "save_fold_checkpoints", False
            ):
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
            if context.is_main:
                assert store is not None
                store.save_fold(
                    run_id, identity, metrics, checkpoint_reference, stored_predictions
                )
            _barrier(context)
            del model, state, selection
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if context.is_main:
            assert store is not None
            store.finish_run(run_id)
        log(f"\nExecução concluída. run_id={run_id}")
    except (Exception, KeyboardInterrupt):
        if context.is_main and store is not None:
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
) -> Path:
    """Estima a melhor epoca em holdout e retreina a configuracao em toda a coorte."""
    torch.manual_seed(config["project"]["seed"])
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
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
    _, selection = _fit_candidate(
        settings,
        strategy,
        development_records,
        validation_records,
        resolve_path(config, "processed_images"),
        config,
        hyperparameters,
        device,
        config["project"]["seed"],
    )
    torch.manual_seed(config["project"]["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["project"]["seed"])
    model = build_model(settings).to(device)
    configure_fine_tuning(model, settings["family"], strategy)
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
    # O holdout define apenas a quantidade de epocas. Depois disso, um modelo
    # novo e treinado usando todos os 2.903 pacientes.
    for _ in range(selection["best_epoch"]):
        _step(model, loader, criterion, device, optimizer)
    output_path = Path(output_path)
    if not output_path.is_absolute():
        output_path = Path(config["_root"]) / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "model_settings": settings,
            "strategy": strategy,
            "hyperparameters": hyperparameters,
            "selected_epochs": selection["best_epoch"],
            "holdout_validation_auc": selection["validation_auc"],
            "age_min": config["data"]["age_min"],
            "age_max": config["data"]["age_max"],
            "image_size": config["data"]["image_size"],
        },
        output_path,
    )
    return output_path.resolve()
